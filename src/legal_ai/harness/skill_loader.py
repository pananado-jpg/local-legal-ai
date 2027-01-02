"""2-layer Skill loader (core + domain MD/YAML) -> ADK InstructionProvider."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable

import yaml
from google.adk.agents.readonly_context import ReadonlyContext


def _split_frontmatter(text: str) -> tuple[dict, str]:
    if text.startswith("---\n"):
        parts = text.split("---\n", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            return meta, parts[2].strip()
    return {}, text.strip()


class SkillLoader:
    def __init__(self, skills_dir: pathlib.Path) -> None:
        self.skills_dir = skills_dir
        self._cache: dict[str, tuple[dict, str]] = {}

    def list_domain_skills(self, agent: str | None = None) -> list[dict[str, str]]:
        """R10-H8: Dynamically discover `skills/domain/**/*.md` from YAML frontmatter."""
        domain_dir = self.skills_dir / "domain"
        if not domain_dir.exists():
            return []
        out: list[dict[str, str]] = []
        for md_path in sorted(domain_dir.rglob("*.md")):
            rel = md_path.relative_to(self.skills_dir).with_suffix("").as_posix()
            meta, body = self.load(rel)
            sk_agent = str(meta.get("agent") or "").strip()
            if agent and sk_agent and sk_agent != agent:
                continue
            skill_id = str(meta.get("skill_id") or rel).strip()
            desc = str(meta.get("description") or "").strip()
            if not desc:
                for line in body.splitlines():
                    s = line.strip()
                    if s.startswith("#"):
                        desc = s.lstrip("#").strip()
                        break
            out.append(
                {
                    "skill_id": skill_id,
                    "agent": sk_agent,
                    "description": desc or skill_id,
                }
            )
        return out

    def load(self, skill_id: str, required: bool = False) -> tuple[dict, str]:
        if skill_id in self._cache:
            return self._cache[skill_id]
        path = self.skills_dir / f"{skill_id}.md"
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Required skill file missing: {path} (skills_dir={self.skills_dir})")
            return {}, ""
        parsed = _split_frontmatter(path.read_text(encoding="utf-8"))
        self._cache[skill_id] = parsed
        return parsed

    def compose(
        self,
        base_skill_id: str | None = None,
        domain_skill_id: str | None = None,
        role_appendix: str = "",
        gate_errors: list[str] | None = None,
    ) -> str:
        sections: list[str] = []
        _, common_body = self.load("core/00_common_guardrails", required=True)
        if common_body:
            sections.append(common_body)
        if base_skill_id:
            _, base_body = self.load(base_skill_id, required=True)
            if base_body:
                sections.append(base_body)
        if domain_skill_id:
            _, dom_body = self.load(domain_skill_id)
            if dom_body:
                sections.append(dom_body)
        if role_appendix.strip():
            sections.append(role_appendix.strip())
        if gate_errors:
            err_lines = "\n".join(f"- {e}" for e in gate_errors)
            sections.append(
                "## 【重要：引用検証からの再執筆指示】\n"
                "前回のドラフトに以下の根拠未確認・検証エラーがありました。\n"
                "1. 不足している条文・資料がある場合は、追加のツール枠を使って必ず実在データを確認してください。\n"
                "2. **「了解しました」「撤回します」「修正します」といった差分報告や謝罪メモだけを出力することは厳禁**です。"
                "ユーザーに見える最終回答はこの1通だけのため、前回の調査内容を活かした**完全な最終レポート全文**を最初から最後まで清書して出力してください。\n"
                "3. 誤記したURIを指摘された場合は『※正しいURIは〜』と併記せず、**誤記URIそのものを本文から完全に削除**してツールが返した参照番号（`[S1]` 等）または正規URIへ差し替えてください。\n"
                "4. システム内部の仕組み・ツール名・「引用ゲート」「関所」等の内部呼称には絶対に言及しないでください。\n"
                + err_lines
            )
        return "\n\n---\n\n".join(sections)

    def make_instruction_provider(
        self,
        base_skill_id: str | None = None,
        role_appendix: str = "",
        inject_gate_errors: bool = False,
        state_injections: list[tuple[str, str]] | None = None,
        max_injection_chars: int = 24000,
    ) -> Callable[[ReadonlyContext], str]:
        def _provider(ctx: ReadonlyContext) -> str:
            dom = ctx.state.get("active_domain_skill")
            errs = ctx.state.get("gate:errors") if inject_gate_errors else None
            extra_blocks: list[str] = []
            for label, key in state_injections or []:
                val = ctx.state.get(key)
                if val is not None and val != "" and val != []:
                    rendered = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, indent=2)
                    if max_injection_chars > 0 and len(rendered) > max_injection_chars:
                        rendered = rendered[:max_injection_chars] + "\n... (truncated)"
                    extra_blocks.append(f"## {label} (`state['{key}']`)\n```json\n{rendered}\n```")
            appendix = role_appendix
            if extra_blocks:
                appendix = (appendix + "\n\n" + "\n\n".join(extra_blocks)).strip()
            return self.compose(
                base_skill_id=base_skill_id,
                domain_skill_id=dom,
                role_appendix=appendix,
                gate_errors=errs if isinstance(errs, list) and errs else None,
            )

        return _provider
