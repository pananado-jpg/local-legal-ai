"""ADK Runner entrypoint & CLI for legal-ai-runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from legal_ai.config import RuntimeConfig, load_config
from legal_ai.harness.agents.orchestrator import build_orchestrator


class LegalAiApp:
    def __init__(self, cfg: RuntimeConfig | None = None, override_model: Any = None) -> None:
        self.cfg = cfg or load_config()
        self.root_agent, self.service = build_orchestrator(self.cfg, override_model=override_model)
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            agent=self.root_agent,
            app_name="legal-ai-runtime",
            session_service=self.session_service,
        )

    async def ask(
        self,
        user_text: str,
        user_id: str = "inhouse-user",
        session_id: str = "default-session",
    ) -> dict[str, Any]:
        session = await self.session_service.get_session(
            app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
        )
        if session is None:
            session = await self.session_service.create_session(
                app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
            )

        content = types.Content(role="user", parts=[types.Part(text=user_text)])
        events_trace: list[dict[str, Any]] = []
        final_text = ""

        async for event in self.runner.run_async(user_id=user_id, session_id=session_id, new_message=content):
            text_parts = []
            if event.content and event.content.parts:
                for p in event.content.parts:
                    if getattr(p, "text", None):
                        text_parts.append(p.text)
            joined = "\n".join(text_parts).strip()
            if joined:
                events_trace.append({"author": event.author, "text": joined[:300]})
                if event.author == self.root_agent.name:
                    final_text = joined

        updated = await self.session_service.get_session(
            app_name="legal-ai-runtime", user_id=user_id, session_id=session_id
        )
        state = dict(updated.state) if updated else {}
        return {
            "final_text": final_text,
            "gate_status": state.get("gate:status"),
            "research_packet": state.get("artifact:research_packet"),
            "events": events_trace,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="legal-ai-runtime CLI (Orchestrator + ResearchPipeline)")
    parser.add_argument("query", nargs="?", help="調査・相談内容")
    parser.add_argument("--config", default=None, help="runtime YAML path")
    parser.add_argument("--status", action="store_true", help="公開DB収録状況とe-Gov確認のみ表示")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.status:
        from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

        svc = PublicLegalService(cfg)
        print(
            json.dumps(
                {
                    "env": cfg.env,
                    "llm_model": cfg.llm.model,
                    "allow_external_llm": cfg.llm.allow_external_llm,
                    "hanrei": svc.hanrei.coverage(),
                    "fsa_pc": svc.fsa_pc.coverage(),
                    "synonyms_groups": len(svc.synonyms.groups),
                    "laws_master": len(svc.egov._by_id),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not args.query:
        parser.print_help()
        sys.exit(1)

    app = LegalAiApp(cfg)
    result = asyncio.run(app.ask(args.query))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
