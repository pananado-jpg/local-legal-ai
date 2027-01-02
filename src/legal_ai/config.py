"""Runtime configuration loader for legal-ai-runtime."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import yaml
from pydantic import BaseModel, Field


class LlmConfig(BaseModel):
    provider: str = "openai"
    model: str = "openai/mistral-local"
    api_base: str | None = "http://127.0.0.1:8000/v1"
    api_key: str | None = "local-unused"
    temperature: float = 0.1
    max_tokens: int = 16384
    # reasoning_effort: "low" | "high" | "" (empty string omits the parameter for servers that reject it; None on role overrides inherits reasoning_effort)
    reasoning_effort: str | None = "low"
    research_reasoning_effort: str | None = None
    writing_reasoning_effort: str | None = None
    allow_external_llm: bool = False


class PathsConfig(BaseModel):
    hanrei_db: str = "/data/public/hanrei/hanrei.sqlite"
    fsa_pc_db: str = "/data/public/fsa_pc/fsa_pc.sqlite"
    fsa_gl_db: str = "/data/public/fsa_gl/fsa_gl.sqlite"
    fsa_qa_db: str = "/data/public/fsa_gl/fsa_qa.sqlite"
    reg_news_db: str = "/data/public/reg_news/reg_news.sqlite"
    law_master_json: str = "/data/public/laws/法令名簿_eGov.json"
    synonyms_yaml: str = "/data/public/fsa_pc/synonyms.yaml"
    egov_cache_db: str = "/data/public/laws/egov_cache.sqlite"
    web_cache_db: str = "/data/private/web_cache.sqlite"
    session_db: str = "/data/private/adk_sessions.sqlite"
    audit_db: str = "/data/private/audit_logs.sqlite"
    skills_dir: str = "./skills"
    templates_dir: str = "./templates"
    drafts_dir: str = "/data/private/drafts"


class EgovConfig(BaseModel):
    base_url: str = "https://laws.e-gov.go.jp/api/2"
    cache_ttl_days: int = 7
    timeout_sec: float = 15.0
    allow_network: bool = True


class WebSearchConfig(BaseModel):
    enabled: bool = False
    provider: str = "searxng"
    searxng_url: str = "http://127.0.0.1:8888"
    timeout_sec: float = 12.0
    max_results: int = 8
    allow_page_fetch: bool = True


class GuardsConfig(BaseModel):
    max_tool_response_chars: int = 12000
    max_triage_items: int = 8
    max_verify_iterations: int = 2
    blocked_private_terms: list[str] = Field(default_factory=list)


class ServerConfig(BaseModel):
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "[::1]", "testserver"])
    api_token: str | None = None


class RuntimeConfig(BaseModel):
    env: str = "factory_dev"
    llm: LlmConfig = Field(default_factory=LlmConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    egov: EgovConfig = Field(default_factory=EgovConfig)
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    guards: GuardsConfig = Field(default_factory=GuardsConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolve_path(self, raw: str, base_dir: pathlib.Path | None = None) -> pathlib.Path:
        p = pathlib.Path(raw)
        if p.is_absolute():
            return p
        root = base_dir or pathlib.Path(__file__).resolve().parents[2]
        return (root / p).resolve()


def load_config(config_path: str | pathlib.Path | None = None) -> RuntimeConfig:
    """設定を読み込む。LEGAL_AI_CONFIG 未指定時は安全側（runtime.local.yaml）を既定とし、
    意図せず外部LLM（Gemini等）へ接続する事故（C-1）を防止する。
    """
    env_path = os.environ.get("LEGAL_AI_CONFIG")
    if config_path is None and env_path:
        config_path = env_path
    if config_path is None:
        cfg_dir = pathlib.Path(__file__).resolve().parents[2] / "config"
        local_default = cfg_dir / "runtime.local.yaml"
        example_default = cfg_dir / "runtime.example.yaml"
        config_path = local_default if local_default.exists() else example_default
    p = pathlib.Path(config_path)
    data: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = RuntimeConfig.model_validate(data)
    extra_hosts = os.environ.get("LEGAL_AI_ALLOWED_HOSTS", "").strip()
    if extra_hosts:
        for h in extra_hosts.split(","):
            h_clean = h.strip().lower()
            if h_clean and h_clean not in cfg.server.allowed_hosts:
                cfg.server.allowed_hosts.append(h_clean)
    env_token = os.environ.get("LEGAL_AI_API_TOKEN", "").strip()
    if env_token:
        cfg.server.api_token = env_token
    return cfg
