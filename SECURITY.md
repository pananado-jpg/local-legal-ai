# Security Policy & Confidentiality Boundaries

`local-legal-ai` is designed from the ground up for **in-house legal teams and financial institutions** where client/corporate confidentiality is non-negotiable.

## Built-in Security Guarantees

1. **Local-Only LLM Failsafe (`allow_external_llm: false`)**
   - In production (`config/runtime.local.yaml`), `before_model_callback` and `assert_local_only_if_required()` physically block any LLM API call whose endpoint host is not `127.0.0.1`, `localhost`, or `::1`.
2. **One-Way Knowledge Isolation**
   - Public knowledge stores (court decisions, FSA public comments, statutes) are mounted **Read-Only**. Private matter records and internal playbooks reference public knowledge strictly via unified URIs (`hanrei:`, `fsa_pc:`, `law:`) — never the reverse.
3. **Identifier-Only e-Gov API Access**
   - External requests to Digital Agency's e-Gov Law API v2 transmit **only public `law_id` / `law_revision_id` identifiers** resolved locally from the law master list. No case facts or free-text queries are sent externally.
4. **Deterministic Verification Gates (Zero Trust in LLM Citations)**
   - Citation existence and verbatim excerpt matching are enforced by deterministic Python code (`CitationGateAgent` + `verify_and_hydrate_packet`), never by LLM self-evaluation.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Report privately via GitHub Security Advisories on this repository.
