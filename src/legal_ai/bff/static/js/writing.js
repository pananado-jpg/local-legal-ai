/* Legal Memorandum (.docx) drafting modal, template loader, and preview viewer */
import { state, $, ico, escapeHtml, safeExternalUrl, apiFetch, showToast, switchMobilePane } from "./core.js?v=41";
import { renderMarkdownWithCitations } from "./markdown.js?v=41";
import { openViewer } from "./viewer.js?v=41";

export function openDraftModal() {
  if (!state.activeSessionId) {
    showToast("先に調査を実行してからメモを作成してください", "info");
    return;
  }
  const m = $("draft-modal");
  if (!m) return;
  const titleEl = $("draft-title");
  if (titleEl) {
    titleEl.value = ($("active-session-title")?.textContent || "").trim();
  }
  m.classList.remove("hidden");
  loadWritingTemplates();
}

export function closeDraftModal() {
  const m = $("draft-modal");
  if (m) m.classList.add("hidden");
}

export async function loadWritingTemplates() {
  const sel = $("draft-template");
  if (!sel) return;
  try {
    const res = await apiFetch("/api/writing/templates", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const list = data.templates || [];
    if (!list.length) return;
    sel.innerHTML = list
      .map(
        (t) =>
          `<option value="${escapeHtml(t.template_id)}" ${t.is_default ? "selected" : ""}>${escapeHtml(t.name)}（${escapeHtml(t.font)} / ${escapeHtml(t.numbering_style)}）</option>`
      )
      .join("");
  } catch {
    // keep default option
  }
}

export function renderDraftViewer(draft, opts = {}) {
  const { switchMobile = true, sessionId = state.activeSessionId, record = true } = opts;
  if (record && sessionId) {
    state.sessionViewer.set(sessionId, { kind: "draft", draft });
  }
  state.viewerGen += 1;
  $("viewer-uri-pill").textContent = `${draft.template_id}:${draft.draft_id}`;
  const body = $("viewer-body");
  const dlUrl = safeExternalUrl(draft.download_url) || (String(draft.download_url || "").startsWith("/api/drafts/") ? draft.download_url : "");
  const dlBtn = dlUrl
    ? `<a class="ext-link-btn primary" href="${escapeHtml(dlUrl)}" download="${escapeHtml(draft.docx_filename || "legal_memo.docx")}">${ico("doc", "ico-xs")}<span>Word (.docx) をダウンロード</span></a>`
    : "";
  const criticHtml = (draft.critic_notes || []).length
    ? `<div class="viewer-card">
         <div class="viewer-card-label"><span>レビュー経過（${Number(draft.critic_rounds || 0)}回）</span></div>
         <div class="viewer-text">${escapeHtml((draft.critic_notes || []).join("\n"))}</div>
       </div>`
    : "";
  const missingHtml = (draft.missing_fields || []).length
    ? `<div class="viewer-card">
         <div class="viewer-card-label"><span>未確認事項・要確認前提</span></div>
         <ul class="draft-missing-list">${(draft.missing_fields || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>
       </div>`
    : "";
  const warnHtml = (draft.gate_errors || []).length
    ? `<div class="gate-warning-banner warn">
         <strong>引用チェック要確認事項</strong>
         <ul>${(draft.gate_errors || []).map((e) => `<li>${escapeHtml(e)}</li>`).join("")}</ul>
       </div>`
    : "";

  const gs = String(draft.gate_status || "passed");
  const gsLabel =
    gs === "passed"
      ? "引用・品質検証済"
      : gs === "verification_unavailable"
        ? "照合不能（通信/DB未接続）"
        : "要人手確認";
  const gsClass = gs === "passed" ? "chip-ok" : "chip-warn";

  body.innerHTML = `
    <h3 class="viewer-title">${escapeHtml(draft.title || "Legal Memorandum")}</h3>
    <div class="viewer-meta-grid">
      <span class="chip chip-law with-ico">${ico("doc", "ico-xs")}<span>Legal Memorandum (.docx)</span></span>
      <span class="chip ${gsClass}">${escapeHtml(gsLabel)}</span>
      <span class="badge">ＭＳ Ｐ明朝</span>
      <span class="badge">脚注 ${Number((draft.footnotes || []).length)}件</span>
      ${draft.used_llm ? `<span class="badge">レビュー ${Number(draft.critic_rounds || 0)}回</span>` : `<span class="badge">高速生成</span>`}
    </div>
    <div class="viewer-links">${dlBtn}</div>
    ${warnHtml}
    ${missingHtml}
    ${criticHtml}
    <div class="viewer-card highlight">
      <div class="viewer-card-label"><span>メモ プレビュー（Wordでは引用をすべてページ下部脚注へ配置）</span><span>${escapeHtml(draft.docx_filename || "")}</span></div>
      <div class="msg-body draft-preview-md">${renderMarkdownWithCitations(draft.preview_markdown || "", { allowMermaid: false })}</div>
    </div>
  `;
  body.querySelectorAll(".uri-chip").forEach((b) => b.addEventListener("click", () => openViewer(b.dataset.uri)));
  if (switchMobile) switchMobilePane("pane-right");
}

export async function submitSessionDraft(e, { isSessionRunning, renderActiveRunOverlay, refreshSessions, consumeSessionSse }) {
  e.preventDefault();
  const sid = state.activeSessionId;
  if (!sid) return;
  if (isSessionRunning(sid)) {
    showToast("このセッションは実行中です。完了後に再度お試しください", "warn");
    return;
  }
  const payload = {
    template_id: $("draft-template")?.value || "legal_memo",
    title: $("draft-title")?.value?.trim() || null,
    to: $("draft-to")?.value?.trim() || null,
    from: $("draft-from")?.value?.trim() || null,
    instruction: $("draft-instruction")?.value?.trim() || "",
    extra_notes: $("draft-extra")?.value?.trim() || "",
    use_llm: Boolean($("draft-use-llm")?.checked),
  };

  // Close modal immediately so user can switch sessions freely while Docx generates in background
  closeDraftModal();

  const controller = new AbortController();
  const run = {
    mode: "adk",
    controller,
    steps: new Map([
      [
        "writing_prep",
        {
          step: "writing_prep",
          status: "running",
          label: payload.use_llm
            ? "文書起案を開始しました..."
            : "Word (.docx) を生成中...",
        },
      ],
    ]),
    thoughtText: "",
    answerText: "",
    startedAt: performance.now(),
    autoCollapsed: false,
    thinkElapsedSec: "0.0",
  };
  state.liveRuns.set(sid, run);
  renderActiveRunOverlay(sid);
  refreshSessions();
  showToast("Word (.docx) 生成を開始しました（別セッションへ切替可）", "info");

  const fetchPromise = apiFetch(`/api/sessions/${encodeURIComponent(sid)}/draft/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: controller.signal,
  });
  consumeSessionSse(sid, fetchPromise, run, null);
}

