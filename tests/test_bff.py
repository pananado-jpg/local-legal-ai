"""Offline CI-ready FastAPI BFF + 3-Pane UI tests using generated sample legal DBs."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest
from fastapi.testclient import TestClient

from legal_ai.bff.main import create_app
from legal_ai.config import RuntimeConfig, load_config

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _build_samples(out_dir: pathlib.Path) -> None:
    spec = importlib.util.spec_from_file_location("build_sample_dbs", REPO_ROOT / "examples" / "build_sample_dbs.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build_sample_data(out_dir)


@pytest.fixture
def client(tmp_path: pathlib.Path) -> TestClient:
    sample_dir = tmp_path / "sample_data"
    _build_samples(sample_dir)
    cfg: RuntimeConfig = load_config(REPO_ROOT / "config" / "runtime.example.yaml")
    cfg.paths.hanrei_db = str(sample_dir / "hanrei.sqlite")
    cfg.paths.fsa_pc_db = str(sample_dir / "fsa_pc.sqlite")
    cfg.paths.fsa_gl_db = str(sample_dir / "fsa_gl.sqlite")
    cfg.paths.fsa_qa_db = str(sample_dir / "fsa_qa.sqlite")
    cfg.paths.reg_news_db = str(sample_dir / "reg_news.sqlite")
    cfg.paths.law_master_json = str(sample_dir / "laws_sample.json")
    cfg.paths.egov_cache_db = str(sample_dir / "egov_cache.sqlite")
    cfg.paths.web_cache_db = str(sample_dir / "web_cache.sqlite")
    cfg.paths.session_db = str(sample_dir / "adk_sessions.sqlite")
    cfg.paths.audit_db = str(sample_dir / "audit_logs.sqlite")
    cfg.paths.synonyms_yaml = str(REPO_ROOT / "examples" / "synonyms.yaml")
    cfg.paths.skills_dir = str(REPO_ROOT / "skills")
    cfg.egov.allow_network = False
    return TestClient(create_app(cfg))


def test_ui_static_and_manifest(client: TestClient) -> None:
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "local-legal-ai" in r_root.text
    assert "/static/app.js" in r_root.text

    r_manifest = client.get("/manifest.webmanifest")
    assert r_manifest.status_code == 200
    assert r_manifest.json()["display"] == "standalone"

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    for mod in ("core.js", "markdown.js", "viewer.js", "direct_cards.js", "writing.js"):
        assert client.get(f"/static/js/{mod}").status_code == 200
    assert client.get("/static/icons.svg").status_code == 200
    assert client.get("/static/icon-brand.svg").status_code == 200
    assert client.get("/static/vendor/purify.min.js").status_code == 200
    assert "cdn.jsdelivr.net" not in r_root.text
    assert "default-src 'self'" in (r_root.headers.get("content-security-policy") or "")
    assert "access-control-allow-origin" not in {k.lower() for k in r_root.headers}


def test_security_host_origin_and_session_guards(client: TestClient) -> None:
    assert client.get("/api/sessions", headers={"Host": "evil.example:8088"}).status_code == 403
    assert (
        client.post("/api/sessions", json={"title": "x"}, headers={"Origin": "https://evil.example"}).status_code == 403
    )
    assert client.get("/api/sessions/bad<script>").status_code == 400
    assert client.get("/api/sessions/S-deadbeef").status_code == 404


def test_api_status_and_quick_search_offline(client: TestClient) -> None:
    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    sources = r_status.json()["sources"]
    assert sources["fsa_gl"]["available"] is True
    assert sources["fsa_qa"]["available"] is True
    assert sources["fsa_pc"]["available"] is True
    assert sources["hanrei"]["available"] is True
    assert sources["egov"]["available"] is True

    r_search = client.post("/api/search/quick", json={"query": "銀行法12条の2 外部委託", "limit": 5})
    assert r_search.status_code == 200
    body = r_search.json()
    assert any(it["uri"].startswith("law:356AC0000000059#12-2") for it in body["results"]["law"])
    assert len(body["results"]["fsa_gl"]["items"]) >= 1
    assert len(body["results"]["fsa_pc"]["items"]) >= 1

    # Resolve e-Gov statute, FSA Guideline, Official Q&A, and PubCom in right-pane viewer API
    law_uri = body["results"]["law"][0]["uri"]
    r_law = client.get("/api/viewer/resolve", params={"uri": law_uri})
    assert r_law.status_code == 200
    assert r_law.json()["viewer_kind"] == "law"

    gl_uri = body["results"]["fsa_gl"]["items"][0]["uri"]
    r_gl = client.get("/api/viewer/resolve", params={"uri": gl_uri})
    assert r_gl.status_code == 200
    assert r_gl.json()["viewer_kind"] == "fsa_gl"

    r_qa = client.get("/api/viewer/resolve", params={"uri": "fsa_qa:tob_qa#Q001"})
    assert r_qa.status_code == 200
    assert r_qa.json()["viewer_kind"] == "fsa_qa"

    fsa_uri = body["results"]["fsa_pc"]["items"][0]["uri"]
    r_fsa = client.get("/api/viewer/resolve", params={"uri": fsa_uri})
    assert r_fsa.status_code == 200
    assert r_fsa.json()["viewer_kind"] == "fsa_pc"


def test_session_and_sse_stream_direct_offline(client: TestClient) -> None:
    sid = client.post("/api/sessions", json={"title": "CI Test"}).json()["session_id"]

    events: list[tuple[str, dict]] = []
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/stream",
        json={"message": "銀行法12条の2 外部委託", "mode": "direct"},
    ) as resp:
        assert resp.status_code == 200
        cur_event = None
        for raw_line in resp.iter_lines():
            line = raw_line.strip()
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and cur_event:
                events.append((cur_event, json.loads(line.split(":", 1)[1].strip())))
                cur_event = None

    names = [e[0] for e in events]
    assert "step_update" in names
    assert "assistant_message" in names
    assert "viewer_suggest" in names
    assert "done" in names
