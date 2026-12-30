# Contributing to local-legal-ai

Contributions to core skills, domain skills, MCP adapters, evaluation benchmarks, and UI components are very welcome!

## Development Workflow

```bash
uv sync --extra dev
uv run python examples/build_sample_dbs.py
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run pytest -v
```

## Guidelines
- Never commit real client documents, confidential playbooks, API keys, or local absolute filesystem paths.
- Keep Skills in `skills/` framework-agnostic (pure Markdown + YAML frontmatter).
- All safety gates (citation verification, PII/private-term blocking, local-only enforcement) must be implemented as deterministic Python code with unit tests.
- All contributions are licensed under Apache License 2.0.
