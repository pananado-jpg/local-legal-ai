/* Antigravity-style 3-Pane Legal Workbench Frontend (Browser-Native ES Modules, Zero CDN) */
import {
  state,
  saveWebSearchPrefs,
  DRAFT_NEW_KEY,
  STORAGE_THEME,
  STORAGE_MODE,
  SORT_LABELS,
  $,
  ico,
  escapeHtml,
  formatLocalTime,
  classifyUri,
  safeExternalUrl,
  showToast,
  copyToClipboard,
  apiFetch,
  autoResizeComposer,
  saveCurrentDraft,
  restoreDraftFor,
  persistActiveSessionPointer,
  getInitialSessionIdFromLocation,
  switchMobilePane,
} from "./js/core.js?v=41";
import {
  renderMarkdownWithCitations,
  renderMermaidDiagrams,
} from "./js/markdown.js?v=41";
import { openViewer, resetViewer } from "./js/viewer.js?v=41";
import {
  buildHighlightTerms,
  renderFsaGlHitCardsHtml,
  renderFsaQaHitCardsHtml,
  renderRegNewsHitCardsHtml,
  renderFsaHitCardsHtml,
  renderHanreiHitCardsHtml,
  renderLawCardsHtml,
  attachDirectSearchControls,
} from "./js/direct_cards.js?v=41";
import {
  openDraftModal,
  closeDraftModal,
  renderDraftViewer,
  submitSessionDraft as submitSessionDraftCore,
} from "./js/writing.js?v=41";

function submitSessionDraft(e) {
  return submitSessionDraftCore(e, {
    isSessionRunning,
    renderActiveRunOverlay,
    refreshSessions,
    consumeSessionSse,
  });
}

async function fetchStatus() {
  const res = await apiFetch("/api/status", { cache: "no-store" });
  if (!res.ok) {
    $("env-badge").textContent = res.status === 401 ? "auth required" : `error (${res.status})`;
    return;
  }
  const data = await res.json();
  state.statusData = data;
  if (Array.isArray(data.sources?.schemes) && data.sources.schemes.length) {
    state.knownSchemes = data.sources.schemes;
  }
  $("env-badge").textContent = `${data.env} | ${data.llm.allow_external_llm ? "dev" : "local-only"}`;

  const fsa = data.sources.fsa_pc;
  const fsaGl = data.sources.fsa_gl || { available: false };
  const fsaQa = data.sources.fsa_qa || { available: false };
  const regNews = data.sources.reg_news || { available: false };
  const webSearch = data.sources.web_search || { enabled: false, available: false };
  const hanrei = data.sources.hanrei;
  state.webSearchSupported = Boolean(webSearch.enabled);
  // R8-H6: Only disable toggle if server lacks support; never overwrite user's explicit OFF choice in __new__ or active session
  if (!state.webSearchSupported) {
    state.webSearch = false;
    updateWebSearchToggleUi();
  } else {
    syncWebSearchForSession(state.activeSessionId);
  }
  const egov = data.sources.egov;
  const llm = data.llm || {};

  const cards = [];
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>ローカル LLM</span>
        <span class="${llm.online ? "status-ok" : "status-off"}">${llm.online ? "ONLINE" : "STANDBY"}</span>
      </div>
      <div class="status-card-sub">
        ${llm.online ? escapeHtml(llm.active_model || llm.model) : "未起動（高速調査は利用可）"}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>監督指針・ガイドラインDB</span>
        <span class="${fsaGl.available ? "status-ok" : "status-off"}">${fsaGl.available ? "ONLINE" : "OFFLINE"}</span>
      </div>
      <div class="status-card-sub">
        ${fsaGl.available ? `${Number(fsaGl.docs).toLocaleString()}文書 / ${Number(fsaGl.sections).toLocaleString()}節（最新改訂 ${escapeHtml(fsaGl.newest || "?")}）` : escapeHtml(fsaGl.note || "未配置")}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>金融庁公式 Q&amp;A / FAQ DB</span>
        <span class="${fsaQa.available ? "status-ok" : "status-off"}">${fsaQa.available ? "ONLINE" : "OFFLINE"}</span>
      </div>
      <div class="status-card-sub">
        ${fsaQa.available ? `${Number(fsaQa.docs).toLocaleString()}文書 / ${Number(fsaQa.qa_total).toLocaleString()}問（最新改訂 ${escapeHtml(fsaQa.newest || "?")}）` : escapeHtml(fsaQa.note || "未配置")}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>金融庁パブコメDB</span>
        <span class="${fsa.available ? "status-ok" : "status-off"}">${fsa.available ? "ONLINE" : "OFFLINE"}</span>
      </div>
      <div class="status-card-sub">
        ${fsa.available ? `${Number(fsa.cases).toLocaleString()}案件 / ${Number(fsa.qa_total).toLocaleString()} Q&amp;A (${escapeHtml(fsa.oldest)}〜${escapeHtml(fsa.newest)})` : escapeHtml(fsa.note || "未配置")}
      </div>
    </div>
  `);
  const egovStatusText = !egov.available
    ? "OFFLINE"
    : egov.allow_network
      ? "ONLINE"
      : "CACHE ONLY";
  const egovStatusCls = egov.available && egov.allow_network ? "status-ok" : "status-off";
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>e-Gov 法令API v2</span>
        <span class="${egovStatusCls}">${egovStatusText}</span>
      </div>
      <div class="status-card-sub">
        法令名簿 ${Number(egov.laws_master_count || 0).toLocaleString()}本 / シソーラス ${escapeHtml(data.sources.synonyms_groups)}グループ${egov.allow_network ? "" : "（外部通信OFF）"}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>当局・SRO 新着アーカイブDB</span>
        <span class="${regNews.available ? "status-ok" : "status-off"}">${regNews.available ? "ONLINE" : "STANDBY"}</span>
      </div>
      <div class="status-card-sub">
        ${regNews.available ? `${Number(regNews.sites || 0)}機関 / ${Number(regNews.total || 0).toLocaleString()}件（${escapeHtml(regNews.oldest || "?")}〜${escapeHtml(regNews.newest || "?")}）` : escapeHtml(regNews.note || "未配置")}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>Web検索（抽象化フィルタ付）</span>
        <span class="${webSearch.available ? "status-ok" : "status-off"}">${webSearch.available ? "ONLINE" : webSearch.enabled ? "STANDBY" : "OFF"}</span>
      </div>
      <div class="status-card-sub">
        ${escapeHtml(webSearch.note || (webSearch.enabled ? "SearXNG 待機中" : "設定OFF"))}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>判例DB (hanrei_DB)</span>
        <span class="${hanrei.available ? "status-ok" : "status-off"}">${hanrei.available ? "ONLINE" : "STANDBY"}</span>
      </div>
      <div class="status-card-sub">
        ${hanrei.available ? `収録 ${Number(hanrei.total || hanrei.build_info?.["入れた件数"] || 0).toLocaleString()}件 (${escapeHtml(hanrei.oldest || "?")}〜${escapeHtml(hanrei.newest || "?")})` : escapeHtml(hanrei.note || "ローカル高速ディスク配置で自動有効化")}
      </div>
    </div>
  `);
  $("db-status-cards").innerHTML = cards.join("");
  const envSummary = $("modal-env-summary");
  if (envSummary) {
    envSummary.textContent = `env: ${data.env} | llm_mode: ${llm.allow_external_llm ? "dev" : "local-only (外部通信ブロック)"}`;
  }
  const dot = $("status-indicator");
  if (dot) {
    const allOk = Boolean(fsa.available && egov.available && (llm.online || hanrei.available));
    dot.classList.toggle("all-ok", allOk);
  }
  const metricsEl = document.querySelector(".welcome-metrics");
  if (metricsEl) {
    metricsEl.innerHTML = buildWelcomeMetricsHtml();
  }
}

function buildWelcomeMetricsHtml() {
  const d = state.statusData;
  if (!d) {
    return `<span><i class="metric-dot law"></i>接続状況を確認中…</span>`;
  }
  const egov = d.sources?.egov || {};
  const gl = d.sources?.fsa_gl || {};
  const qa = d.sources?.fsa_qa || {};
  const fsa = d.sources?.fsa_pc || {};
  const news = d.sources?.reg_news || {};
  const han = d.sources?.hanrei || {};
  const fmtMetric = (avail, val) => (avail ? Number(val || 0).toLocaleString() : "未接続");
  const llmName = d.llm?.online ? escapeHtml(d.llm.active_model || d.llm.model) : "STANDBY";
  const parts = [
    `<span><i class="metric-dot law"></i>法令 <b>${fmtMetric(egov.available, egov.laws_master_count)}</b></span>`,
    `<span><i class="metric-dot gl"></i>監督指針 <b>${fmtMetric(gl.available, gl.sections)}</b></span>`,
    `<span><i class="metric-dot qa"></i>公式Q&amp;A <b>${fmtMetric(qa.available, qa.qa_total)}</b></span>`,
    `<span><i class="metric-dot fsa"></i>パブコメ <b>${fmtMetric(fsa.available, fsa.qa_total)}</b></span>`,
    ...(news.available ? [`<span><i class="metric-dot news"></i>当局新着 <b>${fmtMetric(news.available, news.total)}</b></span>`] : []),
    `<span><i class="metric-dot hanrei"></i>判例 <b>${fmtMetric(han.available, han.total)}</b></span>`,
    `<span><i class="metric-dot llm"></i>${llmName}</span>`,
  ];
  return parts.join(`<span class="metric-sep">·</span>`);
}

function setMode(newMode, opts = {}) {
  const { persist = true } = opts;
  state.mode = newMode === "adk" ? "adk" : "direct";
  if (persist) {
    try {
      localStorage.setItem(STORAGE_MODE, state.mode);
    } catch {
      // ignore
    }
  }
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
  document.querySelectorAll(".welcome-mode-card").forEach((c) => c.classList.toggle("active", c.dataset.mode === state.mode));
  const hint = $("mode-hint");
  if (hint) {
    hint.innerHTML =
      state.mode === "direct"
        ? `${ico("flash", "ico-xs")} 高速調査`
        : `${ico("agent", "ico-xs")} AI調査`;
  }
  const inp = $("chat-input");
  if (inp) {
    inp.placeholder =
      state.mode === "adk"
        ? "AIに法務調査・相談を入力（Ctrl+Enterで送信）"
        : "キーワード・法令名でDBを0.1秒検索（Ctrl+Enterで送信）";
  }
  updateWebSearchToggleUi();
}

function updateWebSearchToggleUi() {
  const btn = $("btn-web-search");
  if (!btn) return;
  const show = Boolean(state.webSearchSupported && state.mode === "adk");
  btn.classList.toggle("hidden", !show);
  btn.classList.toggle("active", Boolean(state.webSearch));
  btn.setAttribute("aria-pressed", state.webSearch ? "true" : "false");
  const sp = btn.querySelector("span");
  if (sp) sp.textContent = state.webSearch ? "Web検索: ON" : "Web検索: OFF";
}

function setWebSearch(enabled, opts = {}) {
  const { sid = state.activeSessionId } = opts;
  const key = sid || DRAFT_NEW_KEY;
  state.webSearch = Boolean(enabled);
  state.sessionWebSearch[key] = state.webSearch;
  saveWebSearchPrefs();
  updateWebSearchToggleUi();
}

function syncWebSearchForSession(sid) {
  // R8-H6: Persist explicit OFF/ON choices for both existing sessions and pending "__new__" chats across reloads & status checks
  const key = sid || DRAFT_NEW_KEY;
  if (Object.prototype.hasOwnProperty.call(state.sessionWebSearch, key)) {
    state.webSearch = Boolean(state.webSearchSupported && state.sessionWebSearch[key]);
  } else {
    state.webSearch = Boolean(state.webSearchSupported);
  }
  updateWebSearchToggleUi();
}

function buildWelcomeHtml() {
  return `
    <div class="welcome-hero">
      <div class="welcome-emblem" aria-hidden="true">${ico("brand", "ico-xl")}</div>
      <h2 class="welcome-heading">local-legal-ai</h2>
      <div class="welcome-metrics">${buildWelcomeMetricsHtml()}</div>
      <div class="welcome-mode-grid">
        <button type="button" class="welcome-mode-card ${state.mode === "direct" ? "active" : ""}" data-mode="direct">
          <div class="wmc-head">
            <span class="with-ico">${ico("flash", "ico-sm")}<span>高速調査</span></span>
            <span class="wmc-tag">0.1s</span>
          </div>
        </button>
        <button type="button" class="welcome-mode-card ${state.mode === "adk" ? "active" : ""}" data-mode="adk">
          <div class="wmc-head">
            <span class="with-ico">${ico("agent", "ico-sm")}<span>AI調査</span></span>
            <span class="wmc-tag">ADK</span>
          </div>
        </button>
      </div>
    </div>
  `;
}

function abortSessionStream(sessionId) {
  const run = state.liveRuns.get(sessionId);
  if (run) {
    try {
      run.controller.abort();
    } catch {
      // ignore
    }
    state.liveRuns.delete(sessionId);
  }
}

function isSessionRunning(sessionId) {
  return Boolean(sessionId && state.liveRuns.has(sessionId));
}

function syncComposerState() {
  const running = isSessionRunning(state.activeSessionId);
  const btnSend = $("btn-send");
  const btnStop = $("btn-stop");
  const btnReload = $("btn-reload-active");
  if (btnSend) {
    btnSend.disabled = running;
    btnSend.classList.toggle("hidden", running);
  }
  if (btnStop) {
    btnStop.classList.toggle("hidden", !running);
  }
  if (btnReload) {
    btnReload.classList.toggle("hidden", !state.activeSessionId);
  }
}

async function stopActiveSession() {
  const sid = state.activeSessionId;
  if (!sid || !isSessionRunning(sid)) return;
  abortSessionStream(sid);
  try {
    await apiFetch(`/api/sessions/${encodeURIComponent(sid)}/cancel`, { method: "POST" });
  } catch {
    // ignore
  }
  if (state.activeSessionId === sid) {
    renderActiveRunOverlay(sid);
    showToast("実行を停止しました", "info");
    await loadSession(sid, { preserveScroll: true });
  } else {
    showToast("バックグラウンド実行を停止しました", "info");
    await refreshSessions();
  }
}

function ensureUiClockLoop() {
  if (state.uiClockTimer) return;
  state.uiClockTimer = setInterval(() => {
    if (!state.liveRuns.size) {
      clearInterval(state.uiClockTimer);
      state.uiClockTimer = null;
      return;
    }
    const run = state.liveRuns.get(state.activeSessionId);
    if (!run) return;
    const liveCard = document.querySelector("#chat-feed .msg-card.streaming");
    if (!liveCard) return;
    const sec = ((performance.now() - run.startedAt) / 1000).toFixed(1);
    const clk = liveCard.querySelector(".live-clock");
    if (clk) clk.textContent = `${sec}s`;
    if (!run.autoCollapsed) {
      const lbl = liveCard.querySelector(".thinking-label");
      if (lbl) lbl.textContent = `推論中...（${run.thoughtText.length.toLocaleString()}文字）`;
    }
  }, 200);
}

function renderActiveRunOverlay(sessionId) {
  const traceBar = $("step-trace-bar");
  const existingCard = document.querySelector("#chat-feed .msg-card.streaming");
  if (existingCard) existingCard.remove();

  const run = state.liveRuns.get(sessionId);
  syncComposerState();
  if (!run) {
    if (traceBar) {
      traceBar.classList.add("hidden");
      traceBar.innerHTML = "";
    }
    return;
  }

  // Restore live step trace bar
  if (traceBar) {
    traceBar.classList.remove("hidden");
    if (run.steps.size) {
      traceBar.innerHTML = Array.from(run.steps.values())
        .map((st) => {
          const iconHtml =
            st.status === "done"
              ? ico("check", "ico-xs")
              : st.status === "warning"
                ? ico("warn", "ico-xs")
                : ico("think", "ico-xs");
          const lbl = escapeHtml(st.label);
          return `<div class="step-line ${escapeHtml(st.status)}" title="${lbl}">${iconHtml}<span>${lbl}</span></div>`;
        })
        .join("");
      traceBar.scrollTop = traceBar.scrollHeight;
    } else {
      traceBar.innerHTML = `<div class="step-line">${ico("think", "ico-xs")}<span>調査を実行中...</span></div>`;
    }
  }

  const pill = $("gate-status-pill");
  if (pill) {
    pill.className = "gate-pill info";
    pill.innerHTML = `${ico("think", "ico-xs")} 実行中`;
  }

  // Always show the live streaming card immediately when a session is running in AI mode (or has thought/answer)
  if (run.mode === "adk" || run.thoughtText || run.answerText) {
    const cardEl = ensureActiveLiveCard(run);
    const tb = cardEl.querySelector(".thinking-body");
    if (tb) {
      tb.textContent = run.thoughtText || "モデルに接続中...";
      tb.scrollTop = tb.scrollHeight;
    }
    if (run.autoCollapsed) {
      const det = cardEl.querySelector(".thinking-panel");
      if (det) {
        det.classList.add("done");
        det.open = false;
        const sum = det.querySelector(".thinking-summary-left");
        if (sum) {
          sum.innerHTML = `<span class="with-ico">${ico("think", "ico-xs")}<span>推論完了（${run.thoughtText.length.toLocaleString()}文字）</span></span>`;
        }
      }
    }
    if (run.answerText) {
      const ab = cardEl.querySelector(".live-answer-body");
      if (ab) {
        ab.innerHTML = renderMarkdownWithCitations(run.answerText, { allowMermaid: false }) + `<span class="live-cursor"></span>`;
      }
    }
  }
  ensureUiClockLoop();
}

function ensureActiveLiveCard(run) {
  let liveCard = document.querySelector("#chat-feed .msg-card.streaming");
  if (liveCard) return liveCard;
  const feed = $("chat-feed");
  const welcome = feed.querySelector(".welcome-hero, .welcome-box");
  if (welcome) welcome.remove();
  liveCard = document.createElement("div");
  liveCard.className = "msg-card assistant streaming";
  const sec = ((performance.now() - run.startedAt) / 1000).toFixed(1);
  liveCard.innerHTML = `
    <div class="msg-role">
      <span class="with-ico">${ico("agent", "ico-xs")}<span>AI調査（推論中）</span></span>
      <span class="live-clock">${sec}s</span>
    </div>
    <details class="thinking-panel" open>
      <summary>
        <span class="thinking-summary-left"><span class="pulse-dot"></span><span class="thinking-label">推論プロセス...</span></span>
        <span class="thinking-summary-hint">折りたたみ</span>
      </summary>
      <div class="thinking-body"></div>
    </details>
    <div class="msg-body live-answer-body"></div>
  `;
  feed.appendChild(liveCard);
  requestAnimationFrame(() => liveCard.scrollIntoView({ behavior: "smooth", block: "start" }));
  ensureUiClockLoop();
  return liveCard;
}

function updateGatePill(gateStatus) {
  const pill = $("gate-status-pill");
  if (!pill) return;
  if (gateStatus === "passed") {
    pill.className = "gate-pill passed";
    pill.innerHTML = `${ico("shield", "ico-xs")} 引用URI実在確認済`;
  } else if (gateStatus === "chat") {
    pill.className = "gate-pill info";
    pill.innerHTML = `${ico("info", "ico-xs")} 対話`;
  } else if (gateStatus === "clarification") {
    pill.className = "gate-pill info";
    pill.innerHTML = `${ico("info", "ico-xs")} 確認質問`;
  } else if (gateStatus === "partial") {
    pill.className = "gate-pill warn";
    pill.innerHTML = `${ico("warn", "ico-xs")} 一部DB未接続`;
  } else if (gateStatus === "query_too_short") {
    pill.className = "gate-pill";
    pill.innerHTML = `${ico("info", "ico-xs")} 未検索`;
  } else if (gateStatus === "web_only") {
    pill.className = "gate-pill warn";
    pill.innerHTML = `${ico("warn", "ico-xs")} Web参考情報のみ`;
  } else if (gateStatus === "no_hits") {
    pill.className = "gate-pill";
    pill.innerHTML = `${ico("check", "ico-xs")} 該当なし`;
  } else if (gateStatus === "verification_unavailable") {
    pill.className = "gate-pill warn";
    pill.innerHTML = `${ico("warn", "ico-xs")} 検証通信エラー`;
  } else if (gateStatus === "escalated_to_human") {
    pill.className = "gate-pill danger";
    pill.innerHTML = `${ico("warn", "ico-xs")} 未検証・要確認`;
  } else {
    pill.className = "gate-pill";
    pill.textContent = "待機中";
  }
}

function syncViewerForSession(rec) {
  if (!rec || !rec.session_id) {
    resetViewer();
    return;
  }
  const saved = state.sessionViewer.get(rec.session_id);
  if (saved) {
    if (saved.kind === "draft" && saved.draft) {
      renderDraftViewer(saved.draft, { switchMobile: false, sessionId: rec.session_id, record: false });
      return;
    }
    if (saved.kind === "uri" && saved.uri) {
      openViewer(saved.uri, { switchMobile: false, sessionId: rec.session_id, record: false });
      return;
    }
  }
  const msgs = rec.messages || [];
  for (let i = msgs.length - 1; i >= 0; i -= 1) {
    const m = msgs[i];
    if (m.role !== "assistant") continue;
    if (m.draft) {
      renderDraftViewer(m.draft, { switchMobile: false, sessionId: rec.session_id, record: true });
      return;
    }
    const cites = m.citations || [];
    if (cites.length) {
      const primary = cites.find((c) => c && c.uri && !String(c.uri).startsWith("web:")) || cites[0];
      if (primary && primary.uri) {
        openViewer(primary.uri, { switchMobile: false, sessionId: rec.session_id, record: true });
        return;
      }
    }
  }
  resetViewer();
}

function startDraftSession() {
  state.viewGen += 1;
  saveCurrentDraft();
  // Never abort running background sessions when starting a new parallel session!
  state.activeSessionId = null;
  state.activeUpdatedAt = null;
  state.activeMessageCount = 0;
  persistActiveSessionPointer(null);
  syncWebSearchForSession(null);
  resetViewer();
  $("active-session-title").textContent = "新規調査";
  updateGatePill(null);
  renderMessages([]);
  renderActiveRunOverlay(null);
  restoreDraftFor(null);
  document.querySelectorAll(".session-item.active").forEach((el) => el.classList.remove("active"));
  switchMobilePane("pane-center");
  const inp = $("chat-input");
  if (inp) inp.focus();
}

async function createSession(title = "新規法務調査") {
  // H-C: DOM・activeSessionId を副作用で書き換えず、生成レコードのみ返す
  const res = await apiFetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error(`セッション作成に失敗しました (HTTP ${res.status})`);
  return await res.json();
}

function requestDeleteSession(sessionId) {
  if (state.confirmDeleteSid === sessionId) {
    if (state.confirmDeleteTimer) clearTimeout(state.confirmDeleteTimer);
    state.confirmDeleteSid = null;
    deleteSession(sessionId);
    return;
  }
  state.confirmDeleteSid = sessionId;
  if (state.confirmDeleteTimer) clearTimeout(state.confirmDeleteTimer);
  state.confirmDeleteTimer = setTimeout(() => {
    state.confirmDeleteSid = null;
    renderSessionList();
  }, 3000);
  renderSessionList();
}

async function deleteSession(sessionId) {
  abortSessionStream(sessionId);
  try {
    const res = await apiFetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
    if (!res.ok) {
      showToast(`セッション削除に失敗しました (HTTP ${res.status})`, "warn");
      return;
    }
  } catch {
    showToast("通信エラーにより削除できませんでした", "warn");
    return;
  }
  state.drafts.delete(sessionId);
  state.sessionViewer.delete(sessionId);
  state.unreadDone.delete(sessionId);
  showToast("セッションを削除しました", "info");
  if (state.activeSessionId === sessionId) {
    startDraftSession();
  }
  await refreshSessions();
}

function renderSessionList() {
  const box = $("session-list");
  if (!box) return;
  if (!state.sessions.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = state.sessions
    .map((s) => {
      const safeSid = escapeHtml(s.session_id);
      const running = Boolean(s.running || state.liveRuns.has(s.session_id));
      const isUnread = !running && state.unreadDone.has(s.session_id);
      const isConfirming = state.confirmDeleteSid === s.session_id;
      const runBadge = running
        ? `<span class="session-running-tag"><span class="pulse-dot"></span>実行中</span>`
        : isUnread
          ? `<span class="session-done-tag"><span class="done-dot"></span>完了</span>`
          : "";
      return `
      <div class="session-row">
        <button type="button" class="session-item ${s.session_id === state.activeSessionId ? "active" : ""}" data-sid="${safeSid}">
          <div class="session-item-title">${escapeHtml(s.title)}</div>
          <div class="session-item-meta">${runBadge}<span>${s.message_count}件・${escapeHtml(formatLocalTime(s.updated_at))}</span></div>
        </button>
        <button type="button" class="session-del-btn ${isConfirming ? "confirming" : ""}" data-del-sid="${safeSid}" title="${isConfirming ? "もう一度クリックで削除" : "削除"}">${isConfirming ? "削除?" : ico("close", "ico-xs")}</button>
      </div>
    `;
    })
    .join("");
  box.querySelectorAll(".session-item").forEach((btn) => {
    btn.addEventListener("click", () => loadSession(btn.dataset.sid));
  });
  box.querySelectorAll(".session-del-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      requestDeleteSession(btn.dataset.delSid);
    });
  });
}

async function refreshSessions() {
  const prevById = new Map(state.sessions.map((s) => [s.session_id, s]));
  const res = await apiFetch("/api/sessions?non_empty=true", { cache: "no-store" });
  if (!res.ok) return null;
  const data = await res.json();
  state.sessions = data.sessions || [];

  // Detect background sessions that transitioned from running -> completed on another tab/device
  for (const s of state.sessions) {
    const prev = prevById.get(s.session_id);
    if (prev && prev.running && !s.running && s.session_id !== state.activeSessionId) {
      state.unreadDone.add(s.session_id);
    }
  }
  renderSessionList();
  return state.sessions;
}

async function loadSession(sessionId, opts = {}) {
  const { preserveScroll = false, silent = false } = opts;
  // HIGH-1: 単調増加世代カウンタで遅延応答による画面・下書きの上書きを防止
  const switching = state.activeSessionId !== sessionId;
  if (!silent && switching) {
    saveCurrentDraft();
  }
  const expectedGen = silent ? state.viewGen : ++state.viewGen;
  const expectedActiveForSilent = silent ? state.activeSessionId : sessionId;
  const feed = $("chat-feed");
  const prevScrollTop = preserveScroll && feed ? feed.scrollTop : 0;

  const res = await apiFetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { cache: "no-store" });
  if (state.viewGen !== expectedGen) return false;
  if (silent && state.activeSessionId !== expectedActiveForSilent) return false;
  if (!res.ok) {
    if (!silent) showToast("セッションが見つかりません", "warn");
    return false;
  }
  const rec = await res.json();
  if (state.viewGen !== expectedGen) return false;
  if (silent && state.activeSessionId !== expectedActiveForSilent) return false;

  state.activeSessionId = rec.session_id;
  state.activeUpdatedAt = rec.updated_at;
  state.activeMessageCount = (rec.messages || []).length;
  state.unreadDone.delete(rec.session_id);
  persistActiveSessionPointer(rec.session_id);
  syncWebSearchForSession(rec.session_id);

  $("active-session-title").textContent = rec.title;
  const lastMsg = (rec.messages || [])[(rec.messages || []).length - 1];
  if (switching && lastMsg && (lastMsg.mode === "adk" || lastMsg.mode === "direct")) {
    setMode(lastMsg.mode, { persist: false });
  }
  const lastAssistant = [...(rec.messages || [])].reverse().find((m) => m.role === "assistant");
  updateGatePill(lastAssistant ? lastAssistant.gate_status : null);
  renderMessages(rec.messages || [], { skipScroll: preserveScroll });
  if (preserveScroll && feed) {
    feed.scrollTop = prevScrollTop;
  }
  if (!silent && switching) {
    restoreDraftFor(rec.session_id);
  }
  if (switching) {
    syncViewerForSession(rec);
  }
  if (rec.running && !state.liveRuns.has(rec.session_id)) {
    attachToRunningSession(rec.session_id);
  } else {
    renderActiveRunOverlay(rec.session_id);
  }
  renderSessionList();
  if (!silent) switchMobilePane("pane-center");
  return true;
}

async function syncLatest({ forceActive = false, showFeedback = false } = {}) {
  const btnSide = $("btn-refresh-sessions");
  const btnTop = $("btn-reload-active");
  if (showFeedback) {
    if (btnSide) btnSide.classList.add("spinning");
    if (btnTop) btnTop.classList.add("spinning");
  }
  try {
    const list = await refreshSessions();
    if (!list) return;
    if (state.activeSessionId) {
      const serverMeta = list.find((s) => s.session_id === state.activeSessionId);
      const changedOnServer =
        serverMeta &&
        (serverMeta.updated_at !== state.activeUpdatedAt ||
          serverMeta.message_count !== state.activeMessageCount ||
          (serverMeta.running && !state.liveRuns.has(state.activeSessionId)));
      if (forceActive || (changedOnServer && !state.liveRuns.has(state.activeSessionId))) {
        await loadSession(state.activeSessionId, { preserveScroll: true, silent: true });
      }
    }
    if (showFeedback) {
      showToast("最新状態に同期しました", "ok");
    }
  } finally {
    if (btnSide) btnSide.classList.remove("spinning");
    if (btnTop) btnTop.classList.remove("spinning");
  }
}

function startBackgroundSyncLoop() {
  if (state.syncPollTimer) return;
  state.syncPollTimer = setInterval(() => {
    if (document.hidden) return;
    const anyServerRunning = state.sessions.some((s) => s.running);
    if (state.liveRuns.size > 0 || anyServerRunning) {
      syncLatest({ forceActive: false, showFeedback: false });
    }
  }, 4000);
}


function appendMessageElement(msg, opts = {}) {
  const { skipScroll = false } = opts;
  const feed = $("chat-feed");
  const welcome = feed.querySelector(".welcome-hero, .welcome-box");
  if (welcome) welcome.remove();

  const card = document.createElement("div");
  card.className = `msg-card ${msg.role}`;

  if (msg.role === "user") {
    card.innerHTML = `
      <div class="msg-role"><span>あなた</span><span>${escapeHtml(formatLocalTime(msg.at))}</span></div>
      <div class="msg-body">${escapeHtml(msg.text)}</div>
    `;
  } else {
    const isDirectCards = Boolean(msg.mode === "direct" && msg.direct_results);
    const citesHtml = isDirectCards
      ? ""
      : (msg.citations || [])
          .slice(0, 12)
          .map((c) => {
            const cls = classifyUri(c.uri);
            return `<button type="button" class="uri-chip ${cls}" data-uri="${escapeHtml(c.uri)}">${escapeHtml(c.uri)}</button>`;
          })
          .join("");
    const thoughtHtml = msg.thought_text
      ? `<details class="thinking-panel done">
           <summary>
             <span class="thinking-summary-left with-ico">${ico("think", "ico-xs")}<span>推論プロセス（${msg.thought_text.length.toLocaleString()}文字）</span></span>
             <span class="thinking-summary-hint">展開</span>
           </summary>
           <div class="thinking-body">${escapeHtml(msg.thought_text)}</div>
         </details>`
      : "";
    const gateWarnHtml =
      msg.gate_status === "escalated_to_human" ||
      msg.gate_status === "verification_unavailable" ||
      msg.gate_status === "partial"
        ? `<div class="gate-warning-banner ${msg.gate_status === "escalated_to_human" ? "danger" : "warn"}">
             <strong class="with-ico">${ico("warn", "ico-sm")}<span>${
               msg.gate_status === "verification_unavailable"
                 ? "ソース障害・通信エラーのため一部検証が完了できませんでした"
                 : msg.gate_status === "partial"
                   ? "一部データベースが未接続のため、接続済みソースのみを検索しました"
                   : "一部の引用に未確認の箇所があります（原文をご確認ください）"
             }</span></strong>
             ${
               (msg.gate_errors || msg.research_packet?.missing_or_uncertain || []).length
                 ? `<ul>${(msg.gate_errors || msg.research_packet?.missing_or_uncertain || [])
                     .map((err) => `<li>${escapeHtml(err)}</li>`)
                     .join("")}</ul>`
                 : ""
             }
           </div>`
        : "";
    card.dataset.rawText = msg.text || "";
    const roleLabelHtml =
      msg.mode === "writing"
        ? `${ico("doc", "ico-xs")}<span>文書起案</span>`
        : msg.mode === "adk" && msg.gate_status === "chat"
          ? `${ico("agent", "ico-xs")}<span>AI対話</span>`
          : msg.mode === "adk"
            ? `${ico("agent", "ico-xs")}<span>AI調査</span>`
            : `${ico("flash", "ico-xs")}<span>高速調査</span>`;
    let draftCardHtml = "";
    if (msg.draft) {
      const d = msg.draft;
      const dlUrl =
        safeExternalUrl(d.download_url) ||
        (String(d.download_url || "").startsWith("/api/drafts/") ? d.download_url : "");
      const gs = String(d.gate_status || "passed");
      const gsBadge =
        gs === "passed"
          ? `<span class="chip chip-ok">引用・品質検証済</span>`
          : `<span class="chip chip-warn">要人手確認</span>`;
      draftCardHtml = `
        <div class="draft-result-banner">
          <div class="draft-result-meta">
            <div class="draft-result-title with-ico">${ico("doc", "ico-sm")}<span>${escapeHtml(d.docx_filename || d.title || "legal_memo.docx")}</span></div>
            <div class="draft-result-badges">
              ${gsBadge}
              <span class="badge">ＭＳ Ｐ明朝</span>
              <span class="badge">脚注 ${Number((d.footnotes || []).length)}件</span>
            </div>
          </div>
          <div class="draft-result-actions">
            ${dlUrl ? `<a class="ext-link-btn primary" href="${escapeHtml(dlUrl)}" download="${escapeHtml(d.docx_filename || "legal_memo.docx")}">${ico("doc", "ico-xs")}<span>Word (.docx) ダウンロード</span></a>` : ""}
            <button type="button" class="ext-link-btn btn-open-draft-preview">${ico("link", "ico-xs")}<span>プレビューを開く</span></button>
          </div>
        </div>
      `;
    }
    card.innerHTML = `
      <div class="msg-role">
        <span class="with-ico">${roleLabelHtml}</span>
        <span class="msg-role-right">
          ${msg.mode === "writing" ? "" : `<button type="button" class="msg-draft-btn" title="この調査結果から Legal Memorandum (.docx) を作成">${ico("doc", "ico-xs")}<span>Docx</span></button>`}
          <button type="button" class="msg-copy-btn" title="回答テキストをコピー">${ico("copy", "ico-xs")}</button>
          <span>${escapeHtml(formatLocalTime(msg.at))}</span>
        </span>
      </div>
      ${gateWarnHtml}
      ${thoughtHtml}
      <div class="msg-body">${isDirectCards ? "" : renderMarkdownWithCitations(msg.text)}</div>
      ${draftCardHtml}
      ${citesHtml ? `<div class="citation-bar">${citesHtml}</div>` : ""}
    `;
    if (msg.draft) {
      const previewBtn = card.querySelector(".btn-open-draft-preview");
      if (previewBtn) {
        previewBtn.addEventListener("click", () => renderDraftViewer(msg.draft));
      }
    }
    attachDirectSearchControls(card, msg);
  }

  feed.appendChild(card);
  renderMermaidDiagrams(card);
  if (!skipScroll) {
    if (msg.role === "assistant") {
      requestAnimationFrame(() => {
        card.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } else {
      feed.scrollTop = feed.scrollHeight;
    }
  }
}

function renderMessages(messages, opts = {}) {
  const { skipScroll = false } = opts;
  const feed = $("chat-feed");
  feed.innerHTML = "";
  if (!messages.length) {
    feed.innerHTML = buildWelcomeHtml();
    feed.querySelectorAll(".welcome-mode-card").forEach((card) => {
      card.addEventListener("click", () => {
        setMode(card.dataset.mode);
        const inp = $("chat-input");
        if (inp) inp.focus();
      });
    });
    return;
  }
  for (const m of messages) appendMessageElement(m, { skipScroll: true });
  if (!skipScroll) {
    feed.scrollTop = feed.scrollHeight;
  }
}


async function consumeSessionSse(streamSessionId, fetchPromise, run, originalQuery = null) {
  let receivedAssistant = false;
  let receivedDone = false;
  const isCurrent = () => state.activeSessionId === streamSessionId;

  try {
    const res = await fetchPromise;
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    if (!res.body) {
      throw new Error("ストリーム応答が空です");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const blocks = buf.split(/\r?\n\r?\n/);
      buf = blocks.pop() || "";

      for (const blk of blocks) {
        let evName = "message";
        let dataStr = "";
        for (const line of blk.split(/\r?\n/)) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        let payload;
        try {
          payload = JSON.parse(dataStr);
        } catch {
          continue;
        }

        if (evName === "step_update") {
          if (payload.step !== "orchestrator" && run.steps.has("orchestrator")) {
            run.steps.delete("orchestrator");
          }
          run.steps.set(payload.step, payload);
          // 差し戻し再執筆が始まったら、前回ドラフトが残ったまま末尾に追記される混乱を防ぐためライブ回答欄を切り替え
          if (
            String(payload.step || "").startsWith("CitationGate1") &&
            payload.status === "warning" &&
            String(payload.label || "").includes("再執筆")
          ) {
            run.answerText = "";
            run.autoCollapsed = false;
            if (isCurrent()) {
              const liveCard = document.querySelector("#chat-feed .msg-card.streaming");
              const ab = liveCard?.querySelector(".live-answer-body");
              if (ab) ab.innerHTML = `<div class="muted-note">引用根拠を追加確認し、最終レポートを再構成しています...</div>`;
            }
          }
          if (isCurrent()) {
            const traceBar = $("step-trace-bar");
            if (traceBar) {
              traceBar.classList.remove("hidden");
              traceBar.innerHTML = Array.from(run.steps.values())
                .map((st) => {
                  const iconHtml =
                    st.status === "done"
                      ? ico("check", "ico-xs")
                      : st.status === "warning"
                        ? ico("warn", "ico-xs")
                        : ico("think", "ico-xs");
                  const lbl = escapeHtml(st.label);
                  return `<div class="step-line ${escapeHtml(st.status)}" title="${lbl}">${iconHtml}<span>${lbl}</span></div>`;
                })
                .join("");
              traceBar.scrollTop = traceBar.scrollHeight;
            }
          }
        } else if (evName === "answer_reset") {
          run.answerText = "";
          run.autoCollapsed = false;
          if (isCurrent()) {
            const liveCard = document.querySelector("#chat-feed .msg-card.streaming");
            const det = liveCard?.querySelector(".thinking-panel");
            if (det) {
              det.classList.remove("done");
              det.open = true;
            }
            const ab = liveCard?.querySelector(".live-answer-body");
            if (ab) ab.innerHTML = `<div class="muted-note">引用根拠を追加確認し、最終レポートを再構成しています...</div>`;
          }
        } else if (evName === "thought_delta") {
          run.thoughtText += payload.delta || "";
          run.autoCollapsed = false;
          if (isCurrent()) {
            const cardEl = ensureActiveLiveCard(run);
            const det = cardEl.querySelector(".thinking-panel");
            if (det) {
              det.classList.remove("done");
              if (!det.open) det.open = true;
              const sum = det.querySelector(".thinking-summary-left");
              if (sum) {
                sum.innerHTML = `<span class="pulse-dot"></span><span class="thinking-label">推論中...（${run.thoughtText.length.toLocaleString()}文字）</span>`;
              }
            }
            const tb = cardEl.querySelector(".thinking-body");
            if (tb) {
              tb.textContent = run.thoughtText;
              tb.scrollTop = tb.scrollHeight;
            }
          }
        } else if (evName === "text_delta") {
          if (!run.autoCollapsed) {
            run.autoCollapsed = true;
            run.thinkElapsedSec = ((performance.now() - run.startedAt) / 1000).toFixed(1);
          }
          run.answerText += payload.delta || "";
          if (isCurrent()) {
            const cardEl = ensureActiveLiveCard(run);
            const det = cardEl.querySelector(".thinking-panel");
            if (det && det.open) {
              det.classList.add("done");
              det.open = false;
              const sum = det.querySelector(".thinking-summary-left");
              if (sum) {
                sum.innerHTML = `<span class="with-ico">${ico("think", "ico-xs")}<span>推論完了（${run.thoughtText.length.toLocaleString()}文字）</span></span>`;
              }
            }
            const ab = cardEl.querySelector(".live-answer-body");
            if (ab) {
              ab.innerHTML = renderMarkdownWithCitations(run.answerText, { allowMermaid: false }) + `<span class="live-cursor"></span>`;
            }
          }
        } else if (evName === "assistant_message") {
          receivedAssistant = true;
          if (!payload.thought_text && run.thoughtText) {
            payload.thought_text = run.thoughtText;
          }
          if (isCurrent()) {
            const liveCard = document.querySelector("#chat-feed .msg-card.streaming");
            if (liveCard) liveCard.remove();
            appendMessageElement(payload);
            updateGatePill(payload.gate_status);
            state.activeMessageCount += 1;
            if (payload.at) state.activeUpdatedAt = payload.at;
          } else {
            state.unreadDone.add(streamSessionId);
            showToast(
              payload.draft ? "Word文書（.docx）の作成が完了しました" : "バックグラウンド調査が完了しました",
              "ok"
            );
          }
          // Reset per-step live buffers so chained steps (e.g. research -> write) don't accumulate previous step's thought/answer
          run.thoughtText = "";
          run.answerText = "";
          run.steps.clear();
          run.autoCollapsed = false;
          run.thinkElapsedSec = null;
          run.startedAt = performance.now();
        } else if (evName === "draft_ready" && payload) {
          state.sessionViewer.set(streamSessionId, { kind: "draft", draft: payload });
          if (isCurrent()) renderDraftViewer(payload, { sessionId: streamSessionId });
        } else if (evName === "viewer_suggest" && payload.uri) {
          state.sessionViewer.set(streamSessionId, { kind: "uri", uri: payload.uri });
          if (isCurrent()) openViewer(payload.uri, { sessionId: streamSessionId });
        } else if (evName === "error") {
          throw new Error(payload.detail || "ストリーム処理中にエラーが発生しました");
        } else if (evName === "done") {
          receivedDone = true;
          if (payload.already_done) {
            if (state.liveRuns.get(streamSessionId) === run) {
              state.liveRuns.delete(streamSessionId);
            }
            if (isCurrent()) {
              await loadSession(streamSessionId, { preserveScroll: true, silent: true });
            }
          }
        }
      }
    }
    if (!receivedDone && !receivedAssistant && isCurrent()) {
      throw new Error("サーバーからの応答が途中で切断されました");
    }
  } catch (e) {
    if (e && e.name === "AbortError") {
      return;
    }
    if (isCurrent()) {
      const liveCard = document.querySelector("#chat-feed .msg-card.streaming");
      if (liveCard) liveCard.remove();
      if (!receivedAssistant && originalQuery) {
        $("chat-input").value = originalQuery;
      }
      updateGatePill("verification_unavailable");
      appendMessageElement({ role: "assistant", text: `エラーが発生しました: ${String(e)}`, at: new Date().toISOString() });
    }
  } finally {
    if (state.liveRuns.get(streamSessionId) === run) {
      state.liveRuns.delete(streamSessionId);
    }
    if (isCurrent()) {
      renderActiveRunOverlay(streamSessionId);
    }
    await refreshSessions();
  }
}

function attachToRunningSession(sessionId) {
  if (state.liveRuns.has(sessionId)) return;
  const controller = new AbortController();
  const run = {
    mode: "adk",
    controller,
    steps: new Map(),
    thoughtText: "",
    answerText: "",
    startedAt: performance.now(),
    autoCollapsed: false,
    thinkElapsedSec: "0.0",
  };
  state.liveRuns.set(sessionId, run);
  renderActiveRunOverlay(sessionId);
  const fetchPromise = apiFetch(`/api/sessions/${encodeURIComponent(sessionId)}/events`, {
    method: "GET",
    signal: controller.signal,
  });
  consumeSessionSse(sessionId, fetchPromise, run, null);
}

async function sendQuery(text) {
  const q = text.trim();
  if (!q) return;
  if (state.creatingSession) return;
  if (state.activeSessionId && isSessionRunning(state.activeSessionId)) return;

  // H-C, R8-H6 & R9-M4: Capture mode, sort, and user's webSearch preference BEFORE any await; never let direct-mode queries overwrite the session's ADK Web Search preference with false!
  const startGen = ++state.viewGen;
  const reqMode = state.mode;
  const reqSort = state.sort;
  const webPref = Boolean(state.webSearch);
  const reqWebSearch = Boolean(webPref && state.webSearchSupported && reqMode === "adk");
  let streamSessionId = state.activeSessionId;

  if (!streamSessionId) {
    state.creatingSession = true;
    try {
      const rec = await createSession(q.slice(0, 28));
      streamSessionId = rec.session_id;
      if (reqMode === "adk") {
        state.sessionWebSearch[streamSessionId] = webPref;
        delete state.sessionWebSearch[DRAFT_NEW_KEY];
        saveWebSearchPrefs();
      } else if (Object.prototype.hasOwnProperty.call(state.sessionWebSearch, DRAFT_NEW_KEY)) {
        state.sessionWebSearch[streamSessionId] = Boolean(state.sessionWebSearch[DRAFT_NEW_KEY]);
        delete state.sessionWebSearch[DRAFT_NEW_KEY];
        saveWebSearchPrefs();
      }
      if (state.viewGen === startGen) {
        state.activeSessionId = rec.session_id;
        state.activeUpdatedAt = rec.updated_at;
        state.activeMessageCount = 0;
        persistActiveSessionPointer(rec.session_id);
        $("active-session-title").textContent = rec.title;
      }
    } catch (e) {
      if (state.viewGen === startGen) {
        appendMessageElement({ role: "assistant", text: `エラーが発生しました: ${String(e)}`, at: new Date().toISOString() });
      }
      return;
    } finally {
      state.creatingSession = false;
    }
  }

  const controller = new AbortController();
  const run = {
    mode: reqMode,
    controller,
    steps: new Map(),
    thoughtText: "",
    answerText: "",
    startedAt: performance.now(),
    autoCollapsed: false,
    thinkElapsedSec: "0.0",
  };
  state.liveRuns.set(streamSessionId, run);
  state.drafts.delete(streamSessionId);
  state.drafts.delete(DRAFT_NEW_KEY);

  // ユーザーが新規作成中に別セッションへ切り替えていない場合のみ現在画面へ反映（切替済みならバックグラウンド実行）
  if (state.viewGen === startGen && state.activeSessionId === streamSessionId) {
    $("chat-input").value = "";
    autoResizeComposer();
    state.activeMessageCount += 1;
    switchMobilePane("pane-center");
    appendMessageElement({ role: "user", text: q, at: new Date().toISOString() });
    renderActiveRunOverlay(streamSessionId);
  }
  refreshSessions();

  if (streamSessionId && reqMode === "adk") {
    state.sessionWebSearch[streamSessionId] = webPref;
    saveWebSearchPrefs();
  }
  const fetchPromise = apiFetch(`/api/sessions/${encodeURIComponent(streamSessionId)}/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message: q,
      mode: reqMode,
      sort: reqSort,
      web_search: reqWebSearch,
    }),
    signal: controller.signal,
  });
  consumeSessionSse(streamSessionId, fetchPromise, run, q);
}


function openStatusModal() {
  const m = $("status-modal");
  if (!m) return;
  m.classList.remove("hidden");
  fetchStatus();
}

function closeStatusModal() {
  const m = $("status-modal");
  if (m) m.classList.add("hidden");
}

function initEvents() {
  $("btn-new-session").addEventListener("click", () => startDraftSession());
  $("btn-refresh-sessions").addEventListener("click", () => syncLatest({ forceActive: true, showFeedback: true }));
  $("btn-reload-active").addEventListener("click", () => syncLatest({ forceActive: true, showFeedback: true }));
  $("btn-stop").addEventListener("click", () => stopActiveSession());
  $("btn-open-status").addEventListener("click", () => openStatusModal());
  $("btn-close-status").addEventListener("click", () => closeStatusModal());
  $("btn-refresh-status").addEventListener("click", () => fetchStatus());
  $("btn-close-draft")?.addEventListener("click", () => closeDraftModal());
  $("btn-cancel-draft")?.addEventListener("click", () => closeDraftModal());
  $("draft-modal")?.addEventListener("click", (e) => {
    if (e.target === $("draft-modal")) closeDraftModal();
  });
  $("draft-form")?.addEventListener("submit", submitSessionDraft);
  $("status-modal").addEventListener("click", (e) => {
    if (e.target === $("status-modal")) closeStatusModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeStatusModal();
      closeDraftModal();
    }
  });
  $("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try {
      localStorage.setItem(STORAGE_THEME, next);
    } catch {
      // ignore
    }
    renderMermaidDiagrams($("chat-feed"));
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  $("btn-web-search")?.addEventListener("click", () => {
    setWebSearch(!state.webSearch);
    showToast(
      state.webSearch
        ? "Web検索をONにしました（ローカルLLMで抽象化して検索します）"
        : "Web検索をOFFにしました（ローカルDB・e-Govのみ）",
      "info"
    );
  });

  $("sort-select").addEventListener("change", (e) => {
    state.sort = e.target.value;
  });

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuery($("chat-input").value);
  });

  $("chat-input").addEventListener("input", () => {
    autoResizeComposer();
    saveCurrentDraft();
  });

  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      sendQuery($("chat-input").value);
    }
  });

  document.querySelectorAll(".mobile-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchMobilePane(btn.dataset.target));
  });

  // Auto-sync latest session state whenever user returns to this tab/window
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) syncLatest({ forceActive: false, showFeedback: false });
  });
  window.addEventListener("focus", () => {
    syncLatest({ forceActive: false, showFeedback: false });
  });

  // S-5: Single delegated click handler for all URI chips, Q&A hit cards, draft and copy buttons inside #chat-feed
  $("chat-feed").addEventListener("click", (e) => {
    const draftBtn = e.target.closest(".msg-draft-btn");
    if (draftBtn) {
      e.stopPropagation();
      openDraftModal();
      return;
    }
    const copyBtn = e.target.closest(".msg-copy-btn");
    if (copyBtn) {
      e.stopPropagation();
      const card = copyBtn.closest(".msg-card");
      copyToClipboard(card?.dataset.rawText || card?.querySelector(".msg-body")?.innerText || "", "回答をコピーしました");
      return;
    }
    const chip = e.target.closest(".uri-chip");
    if (chip && chip.dataset.uri) {
      e.stopPropagation();
      openViewer(chip.dataset.uri);
      return;
    }
    const hitCard = e.target.closest(".qa-hit-card");
    if (hitCard && hitCard.dataset.uri && !e.target.closest("a")) {
      document.querySelectorAll(".qa-hit-card.selected").forEach((x) => x.classList.remove("selected"));
      hitCard.classList.add("selected");
      openViewer(hitCard.dataset.uri);
    }
  });
}

(async function boot() {
  try {
    const savedTheme = localStorage.getItem(STORAGE_THEME);
    if (savedTheme === "light" || savedTheme === "dark") {
      document.documentElement.dataset.theme = savedTheme;
    }
    const savedMode = localStorage.getItem(STORAGE_MODE);
    if (savedMode === "adk" || savedMode === "direct") {
      setMode(savedMode, { persist: false });
    } else {
      setMode(state.mode, { persist: false });
    }
  } catch {
    // ignore
  }
  initEvents();
  const bootGen = state.viewGen;
  await Promise.all([fetchStatus(), refreshSessions()]);
  const initialSid = getInitialSessionIdFromLocation();
  if (initialSid && (await loadSession(initialSid, { silent: true }))) {
    // Restored last active session seamlessly across reloads
  } else if (state.viewGen === bootGen) {
    startDraftSession();
  }
  startBackgroundSyncLoop();
})();
