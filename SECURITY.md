# Security Policy & Confidentiality Boundaries

`local-legal-ai` is built for **in-house legal teams and financial institutions** where preventing unintended leakage of confidential matter facts and verifying legal citations are critical requirements.

## 1. Implemented Security Controls

1. **Local-Only LLM Failsafe (`allow_external_llm: false` by default)**
   - `assert_local_only_if_required()` and `before_model_callback` block any LLM request whose endpoint host is not `127.0.0.1`, `localhost`, or `::1`.
   - Enabling an external/LAN LLM endpoint requires **both** `llm.allow_external_llm: true` in YAML **and** the explicit environment variable `LEGAL_AI_ALLOW_EXTERNAL=1`.
   - Local loopback calls bypass `HTTP_PROXY` / `HTTPS_PROXY` (`NO_PROXY` + `ProxyHandler({})` / `trust_env=False`).
2. **Read-Only Public Knowledge Stores**
   - Public SQLite databases (`hanrei.sqlite`, `fsa_pc.sqlite`, `fsa_gl.sqlite`, `fsa_qa.sqlite`, `reg_news.sqlite`) are opened read-only (`?mode=ro`).
3. **Identifier-Only e-Gov Law API v2 Access (`egov.allow_network`)**
   - When enabled, outbound requests to Digital Agency's e-Gov Law API v2 send **only public `law_id` / `law_revision_id` identifiers** verified against the local law master file. No free-text user queries or matter facts are sent.
   - Set `egov.allow_network: false` for fully air-gapped operation using local caches only.
4. **Deterministic Citation Verification (Scope & Limits)**
   - `AnswerCitationGateAgent` and `WritingGateAgent` verify cited URI existence, current-turn retrieval provenance, statute mentions (via LawMaster longest-match), and court decision dates deterministically in Python.
   - **Important limitation**: Deterministic verification catches fabricated URIs, unretrieved statutes, and mismatched case dates, but **cannot guarantee semantic correctness of legal interpretation**. Every output—especially items marked `escalated_to_human`—must be reviewed against the original primary authority by qualified personnel.
5. **Web UI / BFF Hardening**
   - Strict `Host` header allowlist (DNS-rebinding mitigation), same-origin check on mutating requests, Content-Security-Policy (`default-src 'self'`), offline vendored frontend assets (zero CDN calls), and optional bearer/cookie API token (`LEGAL_AI_API_TOKEN`).
6. **Prompt-Injection Isolation**
   - Untrusted external web text, source digests, and draft JSON passed to the Critic are wrapped in user-role data frames with per-request cryptographically random nonces (`legal_ai.harness.untrusted`).

## 2. Optional Web Search Data Flow & Residual Risk

Web search (`web_search.enabled`) is **disabled (`false`) by default**. When an operator explicitly enables it and activates the per-turn Web Search toggle:

1. **Data flow**: The user's question is first abstracted into a generic legal/regulatory search query by the **local LLM** (`web_query_screener.py`), then checked fail-closed against `guards.blocked_private_terms` and PII/entity patterns, before being sent to the configured **local SearXNG** instance (`127.0.0.1:8888`), which queries upstream search engines. Optional page fetches (`web_fetch_page`) enforce public-IP-only DNS/SSRF validation with redirect re-checks.
2. **Residual risk**: Even after local-LLM abstraction, **abstracted legal/regulatory search keywords leave the local machine via SearXNG's upstream engines**, and fetched public web pages are untrusted external content. Organizations with strict zero-egress policies should keep `web_search.enabled: false` and `egov.allow_network: false`.

## 3. Planned (Not Yet Implemented) Controls

- **Interactive Human-in-the-Loop Tool Approval UI (Gate 3)** prior to individual outbound web calls.
- **Private Matter DB Archivist & Provisional Write Gate (Gate 4)**.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Report privately via GitHub Security Advisories on this repository.
