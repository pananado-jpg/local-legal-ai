"""Standard Google ADK `adk web` export module."""

from legal_ai.config import load_config
from legal_ai.harness.agents.orchestrator import build_orchestrator

root_agent, _public_service = build_orchestrator(load_config())
