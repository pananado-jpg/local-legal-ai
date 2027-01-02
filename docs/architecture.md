# Architecture Overview (`local-legal-ai`)

## 1. Core Design Principles

1. **Local-First Execution & Confidentiality Boundary**
   - Public DB collection/rebuilding and synthetic benchmarking stay decoupled from confidential matters.
   - Real legal matters and drafting run against a local OpenAI-compatible LLM server (vLLM / llama.cpp / Ollama) with read-only public SQLite stores (`hanrei.sqlite`, `fsa_pc.sqlite`, `fsa_gl.sqlite`, `fsa_qa.sqlite`, `reg_news.sqlite`, `egov_cache.sqlite`).
2. **Unified URI Addressing Across 7 Source Schemes**
   - Every primary source is referenced through a canonical URI:
     - `law:<law_id>#<article>` (optionally `@YYYY-MM-DD` for historical / upcoming revisions)
     - `hanrei:<hanrei_id>#<para_seq>`
     - `fsa_pc:<pubcom_id>#Q<num>`
     - `fsa_gl:<doc_id>#<section_id>`
     - `fsa_qa:<doc_id>#Q<num>`
     - `reg_news:<item_id>`
     - `web:<hash>` (optional secondary web references; never counted as primary legal authority)
3. **Thin Multi-Agent Orchestration (`LegalOrchestrator` + `AgentRegistry`)**
   - `LegalOrchestrator` plans a minimal ordered agent sequence (`ExecutionPlan`) and selects `0..1` matching domain skill discovered dynamically from `skills/domain/**/*.md`.
   - Specialist agents plug into `AgentRegistry` (`bff/agent_runners/{chat,research,write}.py`) with declarative `produces_material` / `requires_material` contracts so new agents (such as a Contract/Document `review` agent) can be added without modifying planner heuristics.
   - All agents share `SessionWorkspace` (conversation history, attached `documents`, active domain skill, and step results).
4. **Deterministic Verification Gates (Zero Trust in LLM Self-Checks)**
   - **Research Exit (`AnswerCitationGateAgent`)**: Expands short handles (`[S1]` → canonical URI), resolves statute mentions via **longest-match against the loaded e-Gov law master** (plus `internal_document` context isolation so contract/policy clauses never collide with statutes), verifies court case dates and every cited URI against actual tool outputs in the current turn, and loops up to 2 rounds before marking unresolved items `escalated_to_human`.
   - **Writing Exit (`WritingGateAgent` + `LocalJsonCriticAgent`)**: Validates structured JSON against the template schema, checks every citation URI against allowed primary authorities, runs an adversarial Critic pass inside random-nonce user data frames (with Assessment-First Assistant Prefill on local loopback OpenAI servers), and renders `.docx` footnotes deterministically via `python-docx`.

## 2. Implemented vs. Planned Components

| Component | Status | Notes |
|---|---|---|
| `LegalOrchestrator` + `AgentRegistry` + `bff/agent_runners/` | **Implemented** | Local-LLM JSON Prefill Planner + offline fallback |
| `AutonomousLegalResearcher` (`fast` workflow) + Legacy `ResearchPipeline` | **Implemented** | 7 URI schemes, `pub_law_diff`, 2-round `AnswerCitationGateAgent` |
| `WritingPipeline` (`MemoStructurer` → `LocalJsonCriticAgent` → `WritingGate` → `python-docx`) | **Implemented** | Legal Memorandum `.docx` with real page-bottom footnotes |
| Optional SearXNG Web Search (`web_search_client.py` + `web_query_screener.py`) | **Implemented** | Default OFF; local-LLM query abstraction, fail-closed blocklist, SSRF protection |
| 3-Pane Responsive Web/PWA UI (`legal_ai.bff`) | **Implemented** | Offline vendored KaTeX / Mermaid / marked / DOMPurify |
| Contract / Document Reviewer (`review`) | **Planned** | Extension seams (`AgentSpec`, `SessionWorkspace.documents`, `internal_document` context, `harness/untrusted.py`) are ready |
| Private Matter Archivist & Gate 4 (`state='仮'` provisional DB writes) | **Planned** | Not yet implemented |
| Interactive Human-in-the-Loop Tool Confirmation UI (Gate 3) | **Planned** | Web search currently uses per-request UI toggle + automatic local-LLM query abstraction |
| Local Dense Embedding (`ruri-v3-310m`) + Local Reranker | **Planned** | Currently uses SQLite FTS5 + `synonyms.yaml` + LawMaster longest-match |
