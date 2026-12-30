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
    max_tokens: int = 4096
    allow_external_llm: bool = False


class PathsConfig(BaseModel):
    hanrei_db: str = "/data/public/hanrei/hanrei.sqlite"
    fsa_pc_db: str = "/data/public/fsa_pc/fsa_pc.sqlite"
    law_master_json: str = "/data/public/laws/法令名簿_eGov.json"
    synonyms_yaml: str = "/data/public/fsa_pc/synonyms.yaml"
    egov_cache_db: str = "/data/public/laws/egov_cache.sqlite"
    session_db: str = "/data/private/adk_sessions.sqlite"
    audit_db: str = "/data/private/audit_logs.sqlite"
    skills_dir: str = "./skills"


class EgovConfig(BaseModel):
    base_url: str = "https://laws.e-gov.go.jp/api/2"
    cache_ttl_days: int = 7
    timeout_sec: float = 15.0
    allow_network: bool = True


class GuardsConfig(BaseModel):
    max_tool_response_chars: int = 6000
    max_triage_items: int = 8
    max_verify_iterations: int = 2
    blocked_private_terms: list[str] = Field(default_factory=list)


class RuntimeConfig(BaseModel):
    env: str = "factory_dev"
    llm: LlmConfig = Field(default_factory=LlmConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    egov: EgovConfig = Field(default_factory=EgovConfig)
    guards: GuardsConfig = Field(default_factory=GuardsConfig)

    def resolve_path(self, raw: str, base_dir: pathlib.Path | None = None) -> pathlib.Path:
        p = pathlib.Path(raw)
        if p.is_absolute():
            return p
        root = base_dir or pathlib.Path(__file__).resolve().parents[2]
        return (root / p).resolve()


def load_config(config_path: str | pathlib.Path | None = None) -> RuntimeConfig:
    env_path = os.environ.get("LEGAL_AI_CONFIG")
    if config_path is None and env_path:
        config_path = env_path
    if config_path is None:
        base = pathlib.Path(__file__).resolve().parents[2] / "config"
        config_path = base / (
            "runtime.local.yaml"
            if (base / "runtime.local.yaml").exists() and os.environ.get("LEGAL_AI_PROD")
            else "runtime.example.yaml"
        )
    p = pathlib.Path(config_path)
    raw_text = os.path.expandvars(p.read_text(encoding="utf-8"))
    data: dict[str, Any] = yaml.safe_load(raw_text) or {}
    return RuntimeConfig.model_validate(data)
