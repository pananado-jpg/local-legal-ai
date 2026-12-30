# Architecture Overview (`local-legal-ai`)

## 1. 4 Core Design Principles

1. **Factory vs. Local Runtime Separation**
   - Public DB collection/rebuilding, parser maintenance, and synthetic benchmarking run in a development environment with zero confidential data.
   - Real legal matters, contracts, and internal playbooks stay strictly inside the local inference box (e.g., 128GB unified-memory workstation / server running Mistral via OpenAI-compatible local API).
2. **One-Way Public / Private Knowledge Isolation**
   - Public stores (`hanrei.sqlite`, `fsa_pc.sqlite`, `egov_cache.sqlite`) are Read-Only and linked by a single universal key (`e-Gov law_id + article`).
   - Private stores (matters, original documents, clause labels, approved know-how, playbooks) reference public items strictly one-way via **Unified URIs**:
     - `hanrei:H0000004#24`
     - `fsa_pc:P0000001#Q001`
     - `law:356AC0000000059#12-2`
3. **Functional Agent Decomposition (Google ADK)**
   - **Orchestrator (⑤)** routes requests and selects 2-layer Markdown/YAML Skills (`skills/core/*` + `skills/domain/*`) via ADK `InstructionProvider`.
   - **4 Read-Only Legal Functions**: ① Research, ④ Legal Analysis (Yoken-jijitsu & Legal Syllogism), ② Drafting, ③ Review.
   - **1 Dedicated Archivist (⓪)** holds the sole provisional write capability to the private matter DB (humans hold exclusive confirmation authority).
4. **Zero-Trust Deterministic Gates (ADK Callbacks + MCP Gateway)**
   - **Gate 1 (Research Exit)**: Verifies every URI exists in local DB / e-Gov cache and every excerpt matches verbatim, then **hydrates `full_text` directly from the DB in Python** (0% copy error, minimal LLM output tokens).
   - **Gate 2 (Deliverable Exit)**: Prevents introducing citations absent from the analysis sheet; checks dates, amounts, and defined-term consistency.
   - **Gate 3 (External Web Entry)**: Scans for private entity names and requires explicit human approval (ADK Tool Confirmation).
   - **Gate 4 (Private DB Write)**: Enforces provisional state (`state='仮'`) and document provenance on every AI-created record.

## 2. Hybrid Retrieval Strategy (100% Local)

Because stripping case-specific details to safely send queries to cloud embedding APIs degrades retrieval recall, `local-legal-ai` is designed for **100% local embedding + reranking**:

1. **Query Planning (`QueryPlanner`)**: Expands industry jargon (`synonyms.yaml`) and resolves official `law_id` locally.
2. **Parallel Multi-Source Retrieval (`MultiSourceRetriever`, non-AI `BaseAgent`)**: Queries `hanrei_DB`, `fsa_pc_DB`, and `e-Gov API v2 cache` concurrently via `asyncio.gather`.
3. **2-Stage Funnel**:
   - Fast lexical + local dense retrieval (recommended: `cl-nagoya/ruri-v3-310m` for Japanese legal text, `Qwen3-Embedding` for bilingual JP/EN contracts) + local Reranker → Top 30–40 metadata-only candidates.
   - LLM Triage (`TriageSelector`, no tools, Pydantic `TriageList`) → Top 5–8 authoritative & balanced URIs for deep paragraph reading.
4. **Deep Read & Verify Loop (`LoopAgent`, `max_iterations=2`)**: `DeepReader` → `PacketSynthesizer` → `CitationGate1`.
