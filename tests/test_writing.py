"""Tests for the template-agnostic Legal Writing Agent (DraftingBundle -> Critic x2 -> Deterministic Docx)."""

from __future__ import annotations

import io
import json
import pathlib
import sqlite3
import zipfile
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from docx import Document
from fastapi.testclient import TestClient
from google.adk.agents import BaseAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from lxml import etree
from pydantic import PrivateAttr

from legal_ai.bff.main import create_app
from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.agents.writing_pipeline import (
    DeterministicDocxRenderAgent,
    DraftPrepAgent,
    LegalWriterApp,
    WritingGateAgent,
    extract_json_object,
)
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.schemas.research import AuthorityItem
from legal_ai.schemas.writing import DraftingBundle
from legal_ai.writing.docx_footnotes import (
    CT_NS,
    FOOTNOTES_CONTENT_TYPE,
    FOOTNOTES_REL_TYPE,
    HYPERLINK_REL_TYPE,
    R_NS,
    REL_NS,
    W_NS,
)
from legal_ai.writing.registry import TemplateRegistry

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
DEV_CONFIG_PATH = ROOT_DIR / "config" / "runtime.example.yaml"


@pytest.fixture
def writing_cfg(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> RuntimeConfig:
    monkeypatch.setenv("LEGAL_AI_ALLOW_EXTERNAL", "1")
    cfg = load_config(DEV_CONFIG_PATH)
    cfg.paths.session_db = str(tmp_path / "sessions.sqlite")
    cfg.paths.audit_db = str(tmp_path / "audit.sqlite")
    cfg.paths.egov_cache_db = str(tmp_path / "egov_cache.sqlite")
    cfg.paths.drafts_dir = str(tmp_path / "drafts")
    return cfg


def _assert_valid_docx_with_footnotes(
    docx_bytes_or_path: pathlib.Path | bytes, expected_fn_count: int
) -> None:
    """Validate OOXML archive integrity, XML parseability of every part, footnotes relationship, and font."""
    buf = (
        io.BytesIO(docx_bytes_or_path)
        if isinstance(docx_bytes_or_path, (bytes, bytearray))
        else docx_bytes_or_path
    )
    # Opens cleanly with python-docx
    doc = Document(buf)
    assert len(doc.paragraphs) > 0

    if isinstance(docx_bytes_or_path, (bytes, bytearray)):
        buf.seek(0)
    with zipfile.ZipFile(buf, "r") as zf:
        names = set(zf.namelist())
        assert "word/document.xml" in names
        assert "word/styles.xml" in names
        assert "[Content_Types].xml" in names
        assert "word/_rels/document.xml.rels" in names

        # Every XML/RELS part must parse cleanly with lxml
        for name in names:
            if name.endswith((".xml", ".rels")):
                etree.fromstring(zf.read(name))

        doc_xml = etree.fromstring(zf.read("word/document.xml"))
        styles_xml = zf.read("word/styles.xml").decode("utf-8")
        doc_xml_str = zf.read("word/document.xml").decode("utf-8")
        assert "ＭＳ Ｐ明朝" in styles_xml
        assert "ＭＳ Ｐ明朝" in doc_xml_str

        fn_refs = doc_xml.findall(f".//{{{W_NS}}}footnoteReference")
        assert len(fn_refs) == expected_fn_count

        if expected_fn_count > 0:
            assert "word/footnotes.xml" in names
            fn_bytes = zf.read("word/footnotes.xml")
            fn_str = fn_bytes.decode("utf-8")
            assert "ＭＳ Ｐ明朝" in fn_str
            fn_root = etree.fromstring(fn_bytes)
            fn_nodes = fn_root.findall(f"{{{W_NS}}}footnote")
            # Must contain separator (-1), continuationSeparator (0), and 1..N
            ids = [n.get(f"{{{W_NS}}}id") for n in fn_nodes]
            assert "-1" in ids
            assert "0" in ids
            numbered_ids = [i for i in ids if i not in ("-1", "0")]
            assert len(numbered_ids) == expected_fn_count

            ct_root = etree.fromstring(zf.read("[Content_Types].xml"))
            assert any(
                el.get("PartName") == "/word/footnotes.xml"
                and el.get("ContentType") == FOOTNOTES_CONTENT_TYPE
                for el in ct_root.findall(f"{{{CT_NS}}}Override")
            )
            rel_root = etree.fromstring(zf.read("word/_rels/document.xml.rels"))
            assert any(
                el.get("Type") == FOOTNOTES_REL_TYPE
                and el.get("Target") == "footnotes.xml"
                for el in rel_root.findall(f"{{{REL_NS}}}Relationship")
            )


def test_template_registry_discovers_legal_memo() -> None:
    reg = TemplateRegistry(ROOT_DIR / "templates")
    templates = reg.list_templates()
    assert any(t["template_id"] == "legal_memo" for t in templates)

    tpl = reg.get(None)
    assert tpl.template_id == "legal_memo"
    assert tpl.is_default is True
    assert tpl.font == "ＭＳ Ｐ明朝"
    assert tpl.numbering_style == "1 -> (1) -> (i) -> (a)"
    schema = tpl.load_schema()
    assert "properties" in schema
    assert "sections" in schema["properties"]
    assert callable(tpl.load_renderer())


def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('思考メモ:\n```json\n{"a": 2, "b": "x"}\n```\n以上') == {
        "a": 2,
        "b": "x",
    }
    assert extract_json_object('前置き {"nested": {"k": "{v}"}} 後書き') == {
        "nested": {"k": "{v}"}
    }
    assert extract_json_object("JSONなしテキスト") is None


def test_deterministic_render_docx_structure_and_ooxml_footnotes(
    tmp_path: pathlib.Path,
) -> None:
    reg = TemplateRegistry(ROOT_DIR / "templates")
    tpl = reg.get("legal_memo")
    render_fn = tpl.load_renderer()
    out_docx = tmp_path / "memo_sample.docx"

    fake_db: dict[str, dict[str, Any]] = {
        "law:323AC0000000025#27-23": {
            "found": True,
            "source_type": "law",
            "law_id": "323AC0000000025",
            "law_title": "金融商品取引法",
            "title": "第二十七条の二十三",
            "caption": "（大量保有報告書の提出）",
            "as_of": "2026-04-01",
        },
        "fsa_gl:G001#S1": {
            "found": True,
            "source_type": "fsa_gl",
            "doc_title": "金融商品取引業者等向けの総合的な監督指針",
            "section_raw": "Ⅳ-3-1",
            "heading": "業務運営態勢",
            "as_of": "2026-03-01",
            "page_ref": "p.12",
            "source_url": "https://www.fsa.go.jp/common/law/guide/kinyushohin/index.html",
        },
        "hanrei:H0000001#1": {
            "found": True,
            "source_type": "hanrei",
            "title": "最判平成8年4月26日民集50巻5号1267頁",
            "as_of": "1996-04-26",
            "source_url": "https://www.courts.go.jp/app/hanrei_jp/detail2?id=52321",
        },
    }

    memo_json = {
        "title": "大量保有報告書における共同保有者の判定\x00\x0bについて",
        "to": "経営会議",
        "from": "法務部",
        "date": "2027年1月1日",
        "sections": [
            {
                "heading": "1. 結論",
                "paragraphs": [
                    {
                        "text": "株券等保有割合が5%を超える場合、5営業日以内に大量保有報告書の提出義務が生じる[law:323AC0000000025#27-23]。",
                        "citations": [
                            {
                                "uri": "fsa_gl:G001#S1",
                                "note": "実務上の監督着眼点\x0b参照",
                            }
                        ],
                    }
                ],
            },
            {
                "heading": "法的検討",
                "subsections": [
                    {
                        "heading": "(1) 法令要件の整理",
                        "paragraphs": [
                            {
                                "text": "判例上の規範にも留意する必要がある。",
                                "citations": [{"uri": "hanrei:H0000001#1"}],
                            }
                        ],
                        "table": {
                            "caption": "要件比較表",
                            "headers": ["項目", "基準"],
                            "rows": [["保有割合", "5%超"], ["提出期限", "5営業日以内"]],
                        },
                        "subsections": [
                            {
                                "heading": "(i) 共同保有者の範囲",
                                "bullets": [
                                    {
                                        "text": "議決権行使の合意がある場合の合算対象",
                                        "citations": [
                                            {"label": "黒沼悦郎『金融商品取引法』第2版"}
                                        ],
                                    }
                                ],
                                "subsections": [
                                    {
                                        "heading": "(a) 例外規定の確認",
                                        "paragraphs": [
                                            {
                                                "text": "重要提案行為等の有無を確認する。",
                                                "citations": [],
                                            }
                                        ],
                                    },
                                    {
                                        "heading": "(b) 届出実務上の留意点",
                                        "paragraphs": [
                                            {
                                                "text": "変更報告書の提出要否も併せて確認する。",
                                                "citations": [],
                                            }
                                        ],
                                    },
                                ],
                            },
                            {
                                "heading": "(ii) 保有割合の算定基準",
                                "paragraphs": [
                                    {
                                        "text": "潜在株式を含めた分母・分子の算定を確認する。",
                                        "citations": [],
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "heading": "(2) 提出期限と罰則リスク",
                        "paragraphs": [
                            {
                                "text": "5営業日以内の提出を怠った場合は課徴金対象となる。",
                                "citations": [],
                            }
                        ],
                    },
                ],
            },
        ],
        "missing_fields": ["対象ファンドの最終的な議決権合意書の有無"],
    }

    rendered = render_fn(
        memo_json,
        tpl.docx_template_path,
        out_docx,
        authority_resolver=lambda u: fake_db.get(u, {"found": False}),
    )
    assert out_docx.exists()
    assert len(rendered["footnotes"]) == 4

    # Validate OOXML & footnotes integrity
    _assert_valid_docx_with_footnotes(out_docx, expected_fn_count=4)

    doc = Document(str(out_docx))
    all_para_text = "\n".join(p.text for p in doc.paragraphs)
    all_table_text = "\n".join(
        cell.text for tbl in doc.tables for row in tbl.rows for cell in row.cells
    )
    combined_body = all_para_text + "\n" + all_table_text

    # Header checks: Title, To/From/Date, NO 御中 / 拝啓 / 敬具
    assert "LEGAL MEMORANDUM" in combined_body
    assert "大量保有報告書における共同保有者の判定について" in combined_body
    assert "経営会議" in combined_body
    assert "法務部" in combined_body
    assert "2027年1月1日" in combined_body
    assert "御中" not in combined_body
    assert "拝啓" not in combined_body
    assert "敬具" not in combined_body

    # 4-level numbering checks + duplicate-prefix stripping (must NOT be "1. 1. 結論")
    assert "1. 結論" in all_para_text
    assert "1. 1. 結論" not in all_para_text
    assert "2. 法的検討" in all_para_text
    assert "(1) 法令要件の整理" in all_para_text
    assert "(1) (1)" not in all_para_text
    assert "(i) 共同保有者の範囲" in all_para_text
    assert "(a) 例外規定の確認" in all_para_text

    # All raw URIs must be stripped out of body prose and moved to footnotes
    assert "law:323AC0000000025#27-23" not in all_para_text
    assert "fsa_gl:G001#S1" not in all_para_text
    assert "hanrei:H0000001#1" not in all_para_text

    # Footnotes text contains full official citations WITHOUT raw URI hashes,
    # and URLs are real clickable OOXML <w:hyperlink> elements via word/_rels/footnotes.xml.rels
    with zipfile.ZipFile(out_docx, "r") as zf:
        fn_text = zf.read("word/footnotes.xml").decode("utf-8")
        assert "金融商品取引法第二十七条の二十三" in fn_text
        assert "金融商品取引業者等向けの総合的な監督指針" in fn_text
        assert "最判平成8年4月26日" in fn_text
        assert "黒沼悦郎『金融商品取引法』第2版" in fn_text
        assert "[law:" not in fn_text
        assert "[fsa_gl:" not in fn_text
        assert "[hanrei:" not in fn_text

        assert "word/_rels/footnotes.xml.rels" in zf.namelist()
        fn_root = etree.fromstring(zf.read("word/footnotes.xml"))
        hl_els = fn_root.findall(f".//{{{W_NS}}}hyperlink")
        assert len(hl_els) == 3  # law, fsa_gl, hanrei all have source_url
        fn_rels = etree.fromstring(zf.read("word/_rels/footnotes.xml.rels"))
        rel_targets = {
            el.get("Id"): el.get("Target")
            for el in fn_rels.findall(f"{{{REL_NS}}}Relationship")
            if el.get("Type") == HYPERLINK_REL_TYPE
            and el.get("TargetMode") == "External"
        }
        assert len(rel_targets) == 3
        for hl in hl_els:
            rid = hl.get(f"{{{R_NS}}}id")
            assert rid in rel_targets
            assert rel_targets[rid].startswith("https://")


def test_drafting_bundle_from_session_messages() -> None:
    messages = [
        {
            "role": "user",
            "text": "誤振込みの成立と払戻請求の可否について",
            "at": "2027-01-01T10:00:00+09:00",
        },
        {
            "role": "assistant",
            "mode": "adk",
            "text": "最判平成8年4月26日は預金債権の成立を認めている。",
            "research_packet": {
                "authorities": [
                    {
                        "uri": "hanrei:H0000001#1",
                        "source_type": "hanrei",
                        "title": "最判平成8年4月26日",
                        "excerpt": "受取人は銀行に対し預金債権を取得する。",
                    }
                ]
            },
            "citations": [
                {"uri": "hanrei:H0000001#1", "title": "重複テスト"},
                {"uri": "law:129AC0000000089#703", "title": "民法703条"},
            ],
        },
    ]
    bundle = DraftingBundle.from_session_messages(
        messages,
        doc_meta={"to": "法務部長", "from": "担当弁護士"},
        session_id="S-12345678",
    )
    assert bundle.doc_meta.to == "法務部長"
    assert bundle.doc_meta.from_ == "担当弁護士"
    assert len(bundle.materials) == 2
    assert [a.uri for a in bundle.authorities] == [
        "hanrei:H0000001#1",
        "law:129AC0000000089#703",
    ]


class _FakeStructurer(BaseAgent):
    _calls: int = PrivateAttr(default=0)
    _rounds: list[str] = PrivateAttr(default_factory=list)
    _seen_feedbacks: list[str] = PrivateAttr(default_factory=list)

    def __init__(self, rounds: list[str]) -> None:
        super().__init__(name="FakeStructurer")
        self._rounds = rounds

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        fb = str(ctx.session.state.get("writing:critic_feedback") or "")
        self._seen_feedbacks.append(fb)
        idx = min(self._calls, len(self._rounds) - 1)
        self._calls += 1
        out = self._rounds[idx]
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=out)]),
            actions=EventActions(state_delta={"writing:draft_json_raw": out}),
        )


class _FakeCritic(BaseAgent):
    _calls: int = PrivateAttr(default=0)
    _rounds: list[str] = PrivateAttr(default_factory=list)

    def __init__(self, rounds: list[str]) -> None:
        super().__init__(name="FakeCritic")
        self._rounds = rounds

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        idx = min(self._calls, len(self._rounds) - 1)
        self._calls += 1
        out = self._rounds[idx]
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=out)]),
            actions=EventActions(state_delta={"writing:critic_review_raw": out}),
        )


@pytest.mark.asyncio
async def test_writing_pipeline_two_loop_critic_and_gate(
    writing_cfg: RuntimeConfig, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 1: hallucinated URI + Critic major issue -> retry_needed. Round 2: fixed -> passed -> valid .docx."""
    svc = PublicLegalService(writing_cfg)
    verified_uri = "hanrei:H0000001#1"

    def _fake_get_text(uri: str, context_window: int = 0) -> dict[str, Any]:
        if uri == verified_uri:
            return {
                "found": True,
                "uri": verified_uri,
                "source_type": "hanrei",
                "title": "最判平成8年4月26日",
                "as_of": "1996-04-26",
                "full_text": "誤振込みであっても預金債権は成立する。",
            }
        return {"found": False, "error": "not_found", "error_kind": "not_found"}

    monkeypatch.setattr(svc, "get_text", _fake_get_text)
    reg = TemplateRegistry(ROOT_DIR / "templates")

    round1_draft = json.dumps(
        {
            "title": "誤振込みに関する法的検討",
            "to": "法務部長",
            "from": "法務部",
            "date": "2027年1月1日",
            "sections": [
                {
                    "heading": "結論",
                    "paragraphs": [
                        {
                            "text": "預金債権は成立しない。",
                            "citations": [{"uri": "hanrei:H9999999#99"}],
                        }
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )
    round2_draft = json.dumps(
        {
            "title": "誤振込みに関する法的検討",
            "to": "法務部長",
            "from": "法務部",
            "date": "2027年1月1日",
            "sections": [
                {
                    "heading": "結論",
                    "paragraphs": [
                        {
                            "text": "判例上、誤振込みであっても受取人の預金債権は成立する。",
                            "citations": [{"uri": verified_uri}],
                        }
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )
    round1_critic = json.dumps(
        {
            "approved": False,
            "overall_assessment": "結論が判例と逆であり修正が必要。",
            "issues": [
                {
                    "severity": "major",
                    "section_ref": "1. 結論",
                    "problem": "最判平成8年4月26日の結論と逆になっている。",
                    "fix_instruction": "預金債権は成立する旨へ修正せよ。",
                }
            ],
        },
        ensure_ascii=False,
    )
    round2_critic = json.dumps(
        {
            "approved": True,
            "overall_assessment": "根拠と結論が整合しており実務上問題ない。",
            "issues": [],
        },
        ensure_ascii=False,
    )

    fake_struct = _FakeStructurer([round1_draft, round2_draft])
    fake_critic = _FakeCritic([round1_critic, round2_critic])

    wf = SequentialAgent(
        name="TestWritingWorkflow",
        sub_agents=[
            DraftPrepAgent("DraftPrep", service=svc, registry=reg),
            LoopAgent(
                name="TestCriticLoop",
                sub_agents=[
                    fake_struct,
                    fake_critic,
                    WritingGateAgent(
                        "WritingGate", service=svc, registry=reg, max_iterations=2
                    ),
                ],
                max_iterations=2,
            ),
            DeterministicDocxRenderAgent(
                "DeterministicDocxRender",
                service=svc,
                registry=reg,
                drafts_dir=tmp_path / "drafts",
            ),
        ],
    )

    bundle = DraftingBundle(
        instruction="誤振込みの判例法理をメモにまとめよ。",
        authorities=[
            AuthorityItem(
                uri=verified_uri,
                source_type="hanrei",
                title="最判平成8年4月26日",
                excerpt="誤振込みであっても預金債権は成立する。",
                relevance="誤振込みにおける預金債権成立のリーディングケース",
            )
        ],
    )
    ss = InMemorySessionService()
    await ss.create_session(
        app_name="test-writer",
        user_id="u1",
        session_id="w1",
        state={"drafting:bundle": bundle.model_dump(by_alias=True)},
    )
    runner = Runner(agent=wf, app_name="test-writer", session_service=ss)
    async for _ in runner.run_async(
        user_id="u1",
        session_id="w1",
        new_message=types.Content(role="user", parts=[types.Part(text="start")]),
    ):
        pass

    sess = await ss.get_session(app_name="test-writer", user_id="u1", session_id="w1")
    assert sess is not None
    res = sess.state["artifact:draft_result"]
    assert res["gate_status"] == "passed"
    assert res["critic_rounds"] == 2
    assert len(res["footnotes"]) == 1
    assert "H9999999" in fake_struct._seen_feedbacks[1]
    assert "最判平成8年4月26日" in fake_struct._seen_feedbacks[1]
    _assert_valid_docx_with_footnotes(
        pathlib.Path(res["docx_path"]), expected_fn_count=1
    )


@pytest.mark.asyncio
async def test_writing_gate_blocks_unprovided_uri_when_authorities_empty(
    writing_cfg: RuntimeConfig, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when DraftingBundle has zero authorities, citing an unprovided URI must fail WritingGate."""
    svc = PublicLegalService(writing_cfg)
    monkeypatch.setattr(
        svc,
        "get_text",
        lambda uri, context_window=0: {
            "found": True,
            "uri": uri,
            "source_type": "law",
            "title": "金融商品取引法",
        },
    )
    reg = TemplateRegistry(ROOT_DIR / "templates")
    bad_draft = json.dumps(
        {
            "title": "未提供URIテスト",
            "to": "法務部長",
            "from": "法務部",
            "date": "2027年1月1日",
            "sections": [
                {
                    "heading": "結論",
                    "paragraphs": [
                        {
                            "text": "根拠がある。",
                            "citations": [{"uri": "law:323AC0000000025#40"}],
                        }
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )
    ok_critic = json.dumps({"approved": True, "overall_assessment": "ok", "issues": []})

    wf = SequentialAgent(
        name="TestGateEmptyAuth",
        sub_agents=[
            DraftPrepAgent("DraftPrep", service=svc, registry=reg),
            LoopAgent(
                name="Loop",
                sub_agents=[
                    _FakeStructurer([bad_draft]),
                    _FakeCritic([ok_critic]),
                    WritingGateAgent(
                        "WritingGate", service=svc, registry=reg, max_iterations=1
                    ),
                ],
                max_iterations=1,
            ),
            DeterministicDocxRenderAgent(
                "Render", service=svc, registry=reg, drafts_dir=tmp_path / "drafts"
            ),
        ],
    )
    bundle = DraftingBundle(instruction="素材なしメモ", materials=[], authorities=[])
    ss = InMemorySessionService()
    await ss.create_session(
        app_name="test-writer",
        user_id="u1",
        session_id="w2",
        state={"drafting:bundle": bundle.model_dump(by_alias=True)},
    )
    runner = Runner(agent=wf, app_name="test-writer", session_service=ss)
    async for _ in runner.run_async(
        user_id="u1",
        session_id="w2",
        new_message=types.Content(role="user", parts=[types.Part(text="start")]),
    ):
        pass
    sess = await ss.get_session(app_name="test-writer", user_id="u1", session_id="w2")
    assert sess is not None
    assert sess.state["writing:gate_status"] == "escalated_to_human"
    assert any("未提供URI引用" in e for e in sess.state["writing:gate_errors"])


def test_bff_writing_endpoints_and_session_delete_cleanup(
    writing_cfg: RuntimeConfig, tmp_path: pathlib.Path
) -> None:
    client = TestClient(create_app(writing_cfg))

    # 1. Templates listing
    r_tpl = client.get("/api/writing/templates")
    assert r_tpl.status_code == 200
    assert any(t["template_id"] == "legal_memo" for t in r_tpl.json()["templates"])

    # 2. Standalone DraftingBundle -> deterministic .docx -> download
    standalone_payload = {
        "use_llm": False,
        "bundle": {
            "instruction": "暗号資産交換業の分別管理規制について整理せよ。",
            "template_hint": "legal_memo",
            "doc_meta": {"title": "分別管理メモ", "to": "経営会議", "from": "法務部"},
            "materials": [
                {
                    "source": "user",
                    "title": "ヒアリング",
                    "text": "コールドウォレット管理方針の確認。",
                }
            ],
            "authorities": [],
        },
    }
    r_st = client.post("/api/writing/draft", json=standalone_payload)
    assert r_st.status_code == 200
    d_st = r_st.json()
    assert d_st["template_id"] == "legal_memo"
    assert d_st["used_llm"] is False
    assert d_st["download_url"].startswith("/api/drafts/D-")
    assert "docx_path" not in d_st

    r_dl = client.get(d_st["download_url"])
    assert r_dl.status_code == 200
    assert (
        r_dl.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert "no-store" in r_dl.headers.get("cache-control", "")
    assert "attachment;" in r_dl.headers.get("content-disposition", "")
    _assert_valid_docx_with_footnotes(r_dl.content, expected_fn_count=0)

    # 3. Path traversal / invalid draft_id must be rejected with 400
    assert client.get("/api/drafts/bad<script>/download").status_code == 400
    assert client.get("/api/drafts/..%2Fsecret/download").status_code in (400, 404)
    assert client.get("/api/drafts/D-deadbeef/download").status_code == 404

    # 4. Session-linked draft -> verify SQLite + disk file -> DELETE session -> both purged!
    sid = client.post("/api/sessions", json={"title": "ドラフト削除テスト"}).json()[
        "session_id"
    ]
    assert (
        client.post(f"/api/sessions/{sid}/draft", json={"use_llm": False}).status_code
        == 400
    )

    # Populate session via direct quick search
    r_q = client.post(
        "/api/search/quick",
        json={
            "query": "分別管理",
            "sources": ["fsa_pc"],
            "limit": 2,
            "session_id": sid,
        },
    )
    assert r_q.status_code == 200

    # Inject a message via stream direct mode so session has persisted messages
    r_stream = client.post(
        f"/api/sessions/{sid}/stream",
        json={"message": "分別管理", "mode": "direct"},
    )
    assert r_stream.status_code == 200

    r_sd = client.post(
        f"/api/sessions/{sid}/draft",
        json={
            "template_id": "legal_memo",
            "to": "法務部長",
            "from": "担当",
            "extra_notes": "顧客資産の信託保全を前提とする。",
            "use_llm": False,
        },
    )
    assert r_sd.status_code == 200
    sd = r_sd.json()
    draft_id = sd["draft_id"]
    draft_file = pathlib.Path(writing_cfg.paths.drafts_dir) / f"{draft_id}.docx"
    assert draft_file.exists()
    assert client.get(sd["download_url"]).status_code == 200

    # Delete session -> must remove ui_drafts row AND unlink .docx file
    r_del = client.delete(f"/api/sessions/{sid}")
    assert r_del.status_code == 200
    assert not draft_file.exists()
    assert client.get(sd["download_url"]).status_code == 404

    con = sqlite3.connect(writing_cfg.paths.session_db)
    try:
        cnt = con.execute(
            "SELECT COUNT(*) FROM ui_drafts WHERE draft_id = ?", (draft_id,)
        ).fetchone()[0]
        assert cnt == 0
    finally:
        con.close()


@pytest.mark.asyncio
async def test_legal_writer_app_deterministic_offline(
    writing_cfg: RuntimeConfig,
) -> None:
    writer = LegalWriterApp(writing_cfg)
    bundle = DraftingBundle(
        instruction="簡潔な社内法務メモを作成せよ。",
        doc_meta={"title": "テストメモ", "to": "事業部長", "from": "法務部"},
        materials=[],
    )
    res = await writer.draft(bundle, use_llm=False)
    assert res.docx_path is not None
    assert pathlib.Path(res.docx_path).exists()
    assert "テストメモ" in res.preview_markdown


@pytest.mark.asyncio
async def test_adversarial_writing_regressions_all_ten(
    writing_cfg: RuntimeConfig, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression suite covering all 10 Claude adversarial findings (#1-#10)."""
    from legal_ai.harness.agents.writing_pipeline import (
        _build_source_digest,
        build_fallback_memo_json,
        verify_draft_citations,
    )
    from legal_ai.schemas.writing import MaterialItem

    svc = PublicLegalService(writing_cfg)
    monkeypatch.setattr(
        svc,
        "get_text",
        lambda uri, context_window=0: (
            {"found": True, "uri": uri, "source_type": "law", "title": "実在法"}
            if uri == "law:REAL#1"
            else {"found": False, "error": "not_found", "error_kind": "not_found"}
        ),
    )

    # #1: Fabricated label-only / colon-less / http / table-embedded citations MUST fail verify_draft_citations
    tricky_json = {
        "title": "検証テスト",
        "to": "法務部長",
        "from": "法務部",
        "date": "2027年1月1日",
        "sections": [
            {
                "heading": "結論",
                "paragraphs": [
                    {
                        "text": "検討結果。",
                        "citations": [
                            {"label": "最高裁令和9年（架空）"},
                            {"uri": "民法709条"},
                            {"uri": "https://fake.example/law"},
                        ],
                    }
                ],
                "table": {
                    "caption": "表\x0b\uffffタイトル",
                    "headers": ["項目", "根拠"],
                    "rows": [["A", "[law:FAKE#99]"]],
                },
            }
        ],
    }
    errs, _ = verify_draft_citations(tricky_json, {"law:REAL#1"}, svc)
    assert any("URI欠落" in e for e in errs)
    assert any("不正URI形式" in e for e in errs)
    assert any("未対応スキーム" in e for e in errs)
    assert any("law:FAKE#99" in e for e in errs)

    # #8: Control char + U+FFFF in table caption & footnote must NOT crash render_docx
    reg = TemplateRegistry(ROOT_DIR / "templates")
    tpl = reg.get("legal_memo")
    out_p = tmp_path / "unicode_safe.docx"
    tpl.load_renderer()(
        tricky_json,
        tpl.docx_template_path,
        out_p,
        authority_resolver=lambda u: {"found": False},
    )
    assert out_p.exists()
    with zipfile.ZipFile(out_p, "r") as zf:
        fn_xml = zf.read("word/footnotes.xml").decode("utf-8")
        assert "【未確認】" in fn_xml

    # #2: Deterministic path with fake URI MUST NOT report passed
    writer = LegalWriterApp(writing_cfg, service=svc)
    bad_bundle = DraftingBundle(
        instruction="根拠 [law:FAKE#1] に基づき整理せよ",
        authorities=[
            AuthorityItem(
                uri="law:FAKE#2",
                source_type="law",
                title="架空条文",
                excerpt="架空",
                relevance="架空",
            )
        ],
    )
    bad_res = await writer.draft(bad_bundle, use_llm=False)
    assert bad_res.gate_status == "escalated_to_human"
    assert len(bad_res.gate_errors) >= 1

    # #3: Unresolved Critic critical issue in final round MUST NOT return passed
    clean_draft = json.dumps(
        {
            "title": "Critic遮断テスト",
            "to": "法務部長",
            "from": "法務部",
            "date": "2027年1月1日",
            "sections": [
                {
                    "heading": "結論",
                    "paragraphs": [{"text": "結論のみ。", "citations": []}],
                }
            ],
        },
        ensure_ascii=False,
    )
    critical_critic = json.dumps(
        {
            "approved": False,
            "overall_assessment": "重大な論理矛盾あり。",
            "issues": [
                {
                    "severity": "critical",
                    "section_ref": "1. 結論",
                    "problem": "根拠と逆の結論",
                    "fix_instruction": "修正せよ",
                }
            ],
        },
        ensure_ascii=False,
    )
    wf = SequentialAgent(
        name="CriticBlockTest",
        sub_agents=[
            DraftPrepAgent("DraftPrep", service=svc, registry=reg),
            LoopAgent(
                name="Loop",
                sub_agents=[
                    _FakeStructurer([clean_draft]),
                    _FakeCritic([critical_critic]),
                    WritingGateAgent(
                        "WritingGate", service=svc, registry=reg, max_iterations=1
                    ),
                ],
                max_iterations=1,
            ),
            DeterministicDocxRenderAgent(
                "Render", service=svc, registry=reg, drafts_dir=tmp_path / "d2"
            ),
        ],
    )
    ss = InMemorySessionService()
    await ss.create_session(
        app_name="t",
        user_id="u",
        session_id="s1",
        state={
            "drafting:bundle": DraftingBundle(instruction="テスト").model_dump(
                by_alias=True
            )
        },
    )
    runner = Runner(agent=wf, app_name="t", session_service=ss)
    async for _ in runner.run_async(
        user_id="u",
        session_id="s1",
        new_message=types.Content(role="user", parts=[types.Part(text="go")]),
    ):
        pass
    sess = await ss.get_session(app_name="t", user_id="u", session_id="s1")
    assert sess is not None
    assert sess.state["writing:gate_status"] == "escalated_to_human"
    assert any("CRITICAL" in e for e in sess.state["writing:gate_errors"])

    # #4 & #5: Long session preserves allowed_uris + extra notes + records omission in missing_fields
    long_mats = (
        [
            MaterialItem(source="user", title=f"相談 #{i}", text="あ" * 4200)
            for i in range(1, 6)
        ]
        + [
            MaterialItem(source="researcher", title=f"調査 #{i}", text="い" * 4200)
            for i in range(1, 6)
        ]
        + [
            MaterialItem(
                source="user", title="追加前提・補足メモ", text="最重要の特別前提XYZ"
            )
        ]
    )
    long_bundle = DraftingBundle(
        instruction="長文メモ作成",
        materials=long_mats,
        authorities=[
            AuthorityItem(
                uri="law:REAL#1",
                source_type="law",
                title="実在法1条",
                excerpt="重要な規定",
                relevance="必須根拠",
            )
        ],
    )
    digest, allowed = _build_source_digest(long_bundle, svc, max_chars=12000)
    assert "law:REAL#1" in digest
    assert "最重要の特別前提XYZ" in digest
    assert "law:REAL#1" in allowed

    fb_json = build_fallback_memo_json(long_bundle)
    fb_str = json.dumps(fb_json, ensure_ascii=False)
    assert "最重要の特別前提XYZ" in fb_str
    assert len(fb_json["missing_fields"]) >= 1

    # #7 & #9: Unknown template_id -> 400, invalid standalone session_id -> 400, DELETE /api/drafts/{id} works
    client = TestClient(create_app(writing_cfg))
    r_bad_tpl = client.post(
        "/api/writing/draft",
        json={
            "use_llm": False,
            "bundle": {"instruction": "x", "template_hint": "nonexistent_tpl"},
        },
    )
    assert r_bad_tpl.status_code == 400
    r_bad_sid = client.post(
        "/api/writing/draft",
        json={
            "use_llm": False,
            "bundle": {"instruction": "x", "session_id": "bad<id>"},
        },
    )
    assert r_bad_sid.status_code == 400
    r_ok = client.post(
        "/api/writing/draft",
        json={"use_llm": False, "bundle": {"instruction": "単独削除テスト"}},
    )
    assert r_ok.status_code == 200
    did = r_ok.json()["draft_id"]
    assert client.delete(f"/api/drafts/{did}").status_code == 200
    assert client.get(f"/api/drafts/{did}/download").status_code == 404

    # #9: Broken template manifest doesn't break TemplateRegistry
    tdir = tmp_path / "tpls"
    bad_t = tdir / "broken"
    bad_t.mkdir(parents=True)
    (bad_t / "manifest.yaml").write_text(":::invalid: [yaml", encoding="utf-8")
    (bad_t / "schema.json").write_text("{}", encoding="utf-8")
    (bad_t / "template.docx").write_bytes(b"")
    (bad_t / "render.py").write_text("", encoding="utf-8")
    broken_reg = TemplateRegistry(tdir)
    assert broken_reg.list_templates() == []


@pytest.mark.asyncio
async def test_memo_polish_no_hash_no_lone_subsection_and_chat_intent(
    writing_cfg: RuntimeConfig, tmp_path: pathlib.Path
) -> None:
    """Verify common memo standards: no hash in filename/footnote, lone (i) folded & caught, and chat writing intent."""
    from legal_ai.bff.main import _detect_writing_intent
    from legal_ai.harness.agents.writing_pipeline import _check_outline_singletons

    # 1. Clean filename without draft_id hash
    writer = LegalWriterApp(writing_cfg)
    res = await writer.draft(
        DraftingBundle(
            instruction="TOB規制改正の要点整理",
            doc_meta={"title": "最近のTOB規制の変更内容について"},
        ),
        use_llm=False,
    )
    assert res.docx_filename == "最近のTOB規制の変更内容について.docx"
    assert res.draft_id not in res.docx_filename

    # 2. Lone single subsection detection + deterministic folding (no lonely '(1)' or '(i)')
    lone_json = {
        "title": "単独子項目テスト",
        "to": "法務部",
        "from": "法務部",
        "date": "2027年1月1日",
        "sections": [
            {
                "heading": "法的検討",
                "subsections": [
                    {
                        "heading": "予告公表に関する留意点",
                        "paragraphs": [{"text": "本文。", "citations": []}],
                        "subsections": [
                            {
                                "heading": "予告公表を行う場合のリスク",
                                "paragraphs": [
                                    {"text": "風説の流布リスク。", "citations": []}
                                ],
                            }
                        ],
                    },
                    {
                        "heading": "現行の基本ルール",
                        "paragraphs": [{"text": "30%超ルール。", "citations": []}],
                    },
                ],
            }
        ],
    }
    singletons = _check_outline_singletons(lone_json)
    assert len(singletons) == 1
    assert "予告公表を行う場合のリスク" in singletons[0]

    reg = TemplateRegistry(ROOT_DIR / "templates")
    tpl = reg.get("legal_memo")
    out_lone = tmp_path / "no_lone_i.docx"
    tpl.load_renderer()(lone_json, tpl.docx_template_path, out_lone)
    doc = Document(str(out_lone))
    body_txt = "\n".join(p.text for p in doc.paragraphs)
    assert "(1) 予告公表に関する留意点" in body_txt
    assert "(2) 現行の基本ルール" in body_txt
    assert "予告公表を行う場合のリスク" in body_txt
    assert "(i) 予告公表を行う場合のリスク" not in body_txt

    # 3. Chat autonomous writing intent detection
    assert _detect_writing_intent("メモ書いて", has_prior_research=True) == "write_only"
    assert (
        _detect_writing_intent("今の調査結果をWordにして", has_prior_research=True)
        == "write_only"
    )
    assert (
        _detect_writing_intent(
            "最近TOB規制が改正されたと思うんだけどその内容を調べて、メモにして。",
            has_prior_research=False,
        )
        == "research_then_write"
    )
    assert (
        _detect_writing_intent("メモしておきます、ありがとう", has_prior_research=True)
        is None
    )
    assert (
        _detect_writing_intent("金商法27条の23の要件は？", has_prior_research=False)
        is None
    )

    # 4. Non-blocking /draft/stream SSE endpoint persists message card with draft
    client = TestClient(create_app(writing_cfg))
    sid = client.post("/api/sessions", json={"title": "SSE起案テスト"}).json()[
        "session_id"
    ]
    assert (
        client.post(
            f"/api/sessions/{sid}/stream",
            json={"message": "分別管理", "mode": "direct"},
        ).status_code
        == 200
    )
    r_sse = client.post(
        f"/api/sessions/{sid}/draft/stream",
        json={
            "template_id": "legal_memo",
            "to": "法務部",
            "from": "法務部",
            "use_llm": False,
        },
    )
    assert r_sse.status_code == 200
    assert "event: draft_ready" in r_sse.text
    assert "event: done" in r_sse.text
    sess_after = client.get(f"/api/sessions/{sid}").json()
    assert any(
        m.get("mode") == "writing" and m.get("draft") for m in sess_after["messages"]
    )
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
