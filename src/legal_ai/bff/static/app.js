/* Antigravity-style 3-Pane Legal Workbench Frontend (Zero External CDN, Offline-Ready PWA) */

const state = {
  mode: "direct", // "direct" | "adk"
  sort: "relevance", // "relevance" | "newest" | "oldest"
  activeSessionId: null,
  sessions: [],
  busy: false,
  statusData: null,
};

const SORT_LABELS = {
  relevance: "関連度順",
  newest: "新しい順",
  oldest: "古い順",
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatLocalTime(isoStr) {
  if (!isoStr) return "";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr).slice(11, 16);
  return d.toLocaleTimeString("ja-JP", { hour: "2-digit", minute: "2-digit", hour12: false });
}

function classifyUri(uri) {
  if (uri.startsWith("fsa_pc:")) return "fsa_pc";
  if (uri.startsWith("law:")) return "law";
  if (uri.startsWith("hanrei:")) return "hanrei";
  return "law";
}

function sanitizeHtml(html) {
  return String(html || "")
    .replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, "")
    .replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, "");
}

function replaceUnifiedUrisWithChips(html) {
  // Replace `<code>[law:...]</code>` or `[fsa_pc:...]` or bare `[hanrei:...]` cleanly
  return String(html || "")
    .replace(/<code>\[((?:fsa_pc|law|hanrei):[^\]\s<]+)\]<\/code>/g, (_, uri) => {
      const cls = classifyUri(uri);
      return `<button type="button" class="uri-chip ${cls}" data-uri="${uri}">${uri}</button>`;
    })
    .replace(/\[((?:fsa_pc|law|hanrei):[^\]\s<]+)\]/g, (_, uri) => {
      const cls = classifyUri(uri);
      return `<button type="button" class="uri-chip ${cls}" data-uri="${uri}">${uri}</button>`;
    });
}

function fallbackMarkdown(mdText) {
  const lines = String(mdText || "").split("\n");
  let html = "";
  let inList = false;
  const inline = (line) => {
    let s = escapeHtml(line);
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    return s;
  };
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (line.startsWith("## ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h2>${inline(line.slice(3))}</h2>`;
    } else if (line.startsWith("### ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h3>${inline(line.slice(4))}</h3>`;
    } else if (line.startsWith("#### ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h4>${inline(line.slice(5))}</h4>`;
    } else if (line.startsWith("- ")) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inline(line.slice(2))}</li>`;
    } else if (line.trim().startsWith("> ")) {
      html += `<blockquote>${inline(line.trim().slice(2))}</blockquote>`;
    } else if (line.trim() === "") {
      if (inList) { html += "</ul>"; inList = false; }
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p>${inline(line)}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function renderMarkdownWithCitations(mdText, opts = {}) {
  const { allowMermaid = true } = opts;
  let src = String(mdText || "");

  // 1. Protect fenced code blocks (extracting mermaid blocks separately)
  const codePlaceholders = [];
  const mermaidBlocks = [];
  src = src.replace(/```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g, (full, lang, body) => {
    const l = String(lang || "").trim().toLowerCase();
    if (allowMermaid && (l === "mermaid" || l === "mmd")) {
      const idx = mermaidBlocks.length;
      mermaidBlocks.push(body.trim());
      return `\n\n@@MERMAID_BLOCK_${idx}@@\n\n`;
    }
    const idx = codePlaceholders.length;
    codePlaceholders.push(full);
    return `@@CODE_BLOCK_${idx}@@`;
  });

  // 2. Protect inline code so `$` inside code spans isn't treated as math
  const inlineCodes = [];
  src = src.replace(/`[^`\n]+`/g, (full) => {
    const idx = inlineCodes.length;
    inlineCodes.push(full);
    return `@@INLINE_CODE_${idx}@@`;
  });

  // 3. Extract LaTeX math (block $$...$$ / \[...\] and inline $...$ / \(...\))
  const mathBlocks = [];
  const mathInlines = [];
  src = src.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_, a, b) => {
    const idx = mathBlocks.length;
    mathBlocks.push((a ?? b ?? "").trim());
    return `\n\n@@MATH_BLOCK_${idx}@@\n\n`;
  });
  src = src.replace(/(?<!\\)\$([^\s$][^$\n]*?[^\s$]|[^\s$])\$|\\\(([\s\S]+?)\\\)/g, (_, a, b) => {
    const expr = (a ?? b ?? "").trim();
    // Skip pure currency like $100 without math operators if ambiguous
    if (/^\d[\d,.]*$/.test(expr)) return `$${expr}$`;
    const idx = mathInlines.length;
    mathInlines.push(expr);
    return `@@MATH_INLINE_${idx}@@`;
  });

  // 4. Restore code placeholders before Markdown parsing
  src = src.replace(/@@INLINE_CODE_(\d+)@@/g, (_, i) => inlineCodes[Number(i)]);
  src = src.replace(/@@CODE_BLOCK_(\d+)@@/g, (_, i) => codePlaceholders[Number(i)]);

  // 5. Parse Markdown (GFM tables, nested lists, code blocks) via marked or fallback
  let html = "";
  if (window.marked && typeof window.marked.parse === "function") {
    html = window.marked.parse(src, { gfm: true, breaks: true });
  } else {
    html = fallbackMarkdown(src);
  }
  html = sanitizeHtml(html);

  // 6. Convert unified URIs into interactive viewer chips BEFORE restoring math/mermaid blocks
  html = replaceUnifiedUrisWithChips(html);

  // 7. Restore & render KaTeX math
  const renderMath = (expr, displayMode) => {
    if (window.katex && typeof window.katex.renderToString === "function") {
      try {
        return window.katex.renderToString(expr, { displayMode, throwOnError: false, strict: false });
      } catch {
        // fall through
      }
    }
    return displayMode ? `<pre>${escapeHtml(expr)}</pre>` : `<code>${escapeHtml(expr)}</code>`;
  };
  html = html.replace(/(?:<p>)?@@MATH_BLOCK_(\d+)@@(?:<\/p>)?/g, (_, i) => {
    return `<div class="math-block">${renderMath(mathBlocks[Number(i)], true)}</div>`;
  });
  html = html.replace(/@@MATH_INLINE_(\d+)@@/g, (_, i) => renderMath(mathInlines[Number(i)], false));

  // 8. Restore Mermaid containers for async SVG rendering
  html = html.replace(/(?:<p>)?@@MERMAID_BLOCK_(\d+)@@(?:<\/p>)?/g, (_, i) => {
    const code = escapeHtml(mermaidBlocks[Number(i)]);
    return `<div class="mermaid-wrap" data-mermaid-src="${code}"><div class="mermaid">${code}</div></div>`;
  });

  return html;
}

let mermaidSeq = 0;
async function renderMermaidDiagrams(rootEl) {
  if (!window.mermaid || !rootEl) return;
  const wraps = rootEl.querySelectorAll(".mermaid-wrap");
  if (!wraps.length) return;
  const isDark = document.documentElement.dataset.theme !== "light";
  window.mermaid.initialize({
    startOnLoad: false,
    theme: isDark ? "dark" : "default",
    securityLevel: "loose",
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Kaku Gothic ProN", sans-serif',
  });
  for (const wrap of wraps) {
    const src = wrap.dataset.mermaidSrc || "";
    if (!src) continue;
    try {
      const id = `mmd-svg-${++mermaidSeq}`;
      const { svg } = await window.mermaid.render(id, src);
      wrap.innerHTML = svg;
    } catch (err) {
      wrap.innerHTML = `<div class="mermaid-err">Mermaid図の描画エラー:\n${escapeHtml(src)}</div>`;
    }
  }
}

function switchMobilePane(targetId) {
  document.querySelectorAll(".pane").forEach((p) => p.classList.remove("active-mobile"));
  const el = $(targetId);
  if (el) el.classList.add("active-mobile");
  document.querySelectorAll(".mobile-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.target === targetId);
  });
}

async function fetchStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  state.statusData = data;
  $("env-badge").textContent = `${data.env} | ${data.llm.allow_external_llm ? "dev" : "local-only"}`;

  const fsa = data.sources.fsa_pc;
  const hanrei = data.sources.hanrei;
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
        ${llm.online ? escapeHtml(llm.active_model || llm.model) : "未起動（⚡高速調査は即利用可・LLM起動でADK自動接続）"}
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
        ${fsa.available ? `${Number(fsa.cases).toLocaleString()}案件 / ${Number(fsa.qa_total).toLocaleString()} Q&A (${fsa.oldest}〜${fsa.newest})` : (fsa.note || "未配置")}
      </div>
    </div>
  `);
  cards.push(`
    <div class="status-card">
      <div class="status-card-head">
        <span>e-Gov 法令API v2</span>
        <span class="status-ok">ONLINE</span>
      </div>
      <div class="status-card-sub">
        法令名簿 ${Number(egov.laws_master_count).toLocaleString()}本 / シソーラス ${data.sources.synonyms_groups}グループ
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
        ${hanrei.available ? `収録 ${Number(hanrei.total || hanrei.build_info?.["入れた件数"] || 0).toLocaleString()}件 (${hanrei.oldest || "?"}〜${hanrei.newest || "?"})` : "ローカル高速ディスク配置で自動有効化"}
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
  const lawCnt = d?.sources?.egov?.laws_master_count ? Number(d.sources.egov.laws_master_count).toLocaleString() : "9,594";
  const fsaCnt = d?.sources?.fsa_pc?.qa_total ? Number(d.sources.fsa_pc.qa_total).toLocaleString() : "34,753";
  const hanCnt = d?.sources?.hanrei?.total ? Number(d.sources.hanrei.total).toLocaleString() : "68,045";
  const llmName = d?.llm?.online ? escapeHtml(d.llm.active_model || d.llm.model) : "STANDBY";
  return `
    <span><i class="metric-dot law"></i>法令 <b>${lawCnt}</b></span>
    <span class="metric-sep">·</span>
    <span><i class="metric-dot fsa"></i>パブコメ <b>${fsaCnt}</b></span>
    <span class="metric-sep">·</span>
    <span><i class="metric-dot hanrei"></i>判例 <b>${hanCnt}</b></span>
    <span class="metric-sep">·</span>
    <span><i class="metric-dot llm"></i>${llmName}</span>
  `;
}

function setMode(newMode) {
  state.mode = newMode;
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === newMode));
  document.querySelectorAll(".welcome-mode-card").forEach((c) => c.classList.toggle("active", c.dataset.mode === newMode));
  const hint = $("mode-hint");
  if (hint) {
    hint.textContent =
      newMode === "direct"
        ? "⚡ 実データ高速調査モード（0.1秒・ハルシネーション0%）"
        : "🤖 Google ADK 自律調査モード（目的推論・並列深掘り・関所1検証）";
  }
}

function buildWelcomeHtml() {
  return `
    <div class="welcome-hero">
      <div class="welcome-emblem" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 3v18"/>
          <path d="M5 7h14"/>
          <path d="M3 14l2-7 2 7a2.5 2.5 0 0 1-4 0Z"/>
          <path d="M17 14l2-7 2 7a2.5 2.5 0 0 1-4 0Z"/>
          <path d="M8 21h8"/>
        </svg>
      </div>
      <div class="welcome-kicker">LOCAL-FIRST LEGAL INTELLIGENCE</div>
      <h2 class="welcome-heading">一次資料に基づく、完全ローカル法務調査</h2>
      <p class="welcome-sub">
        法令・金融庁パブコメ・判例の一次情報だけを根拠に、すべての引用を機械検証して提示します。
      </p>
      <div class="welcome-metrics">${buildWelcomeMetricsHtml()}</div>
      <div class="welcome-mode-grid">
        <button type="button" class="welcome-mode-card ${state.mode === "direct" ? "active" : ""}" data-mode="direct">
          <div class="wmc-head"><span>⚡ 高速調査</span><span class="wmc-tag">0.1s</span></div>
          <div class="wmc-desc">キーワード・条文・シソーラス展開で全件を網羅検索し、Q&amp;Aと公式PDFへ即アクセス</div>
        </button>
        <button type="button" class="welcome-mode-card ${state.mode === "adk" ? "active" : ""}" data-mode="adk">
          <div class="wmc-head"><span>🤖 AI 自律調査</span><span class="wmc-tag">ADK + Gate 1</span></div>
          <div class="wmc-desc">目的推論・並列ツール探索・関連性厳選を行い、関所1で検証済みの法務レポートを執筆</div>
        </button>
      </div>
    </div>
  `;
}

function startDraftSession() {
  state.activeSessionId = null;
  $("active-session-title").textContent = "新規法務調査";
  const pill = $("gate-status-pill");
  if (pill) {
    pill.className = "gate-pill";
    pill.textContent = "関所1 待機中";
  }
  const traceBar = $("step-trace-bar");
  if (traceBar) {
    traceBar.classList.add("hidden");
    traceBar.innerHTML = "";
  }
  renderMessages([]);
  document.querySelectorAll(".session-item.active").forEach((el) => el.classList.remove("active"));
  switchMobilePane("pane-center");
  const inp = $("chat-input");
  if (inp) inp.focus();
}

async function createSession(title = "新規法務調査") {
  const res = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  const rec = await res.json();
  state.activeSessionId = rec.session_id;
  $("active-session-title").textContent = rec.title;
  return rec;
}

async function deleteSession(sessionId) {
  await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  if (state.activeSessionId === sessionId) {
    startDraftSession();
  }
  await refreshSessions();
}

async function refreshSessions() {
  const res = await fetch("/api/sessions?non_empty=true");
  const data = await res.json();
  state.sessions = data.sessions || [];
  const box = $("session-list");
  if (!state.sessions.length) {
    box.innerHTML = `<div class="status-card muted">質問を送信すると、ここに履歴が保存されます</div>`;
    return;
  }
  box.innerHTML = state.sessions
    .map(
      (s) => `
      <div class="session-row">
        <button type="button" class="session-item ${s.session_id === state.activeSessionId ? "active" : ""}" data-sid="${s.session_id}">
          <div class="session-item-title">${escapeHtml(s.title)}</div>
          <div class="session-item-meta">${s.message_count}件のやり取り・${escapeHtml(formatLocalTime(s.updated_at))}</div>
        </button>
        <button type="button" class="session-del-btn" data-del-sid="${s.session_id}" title="このセッションを削除">✕</button>
      </div>
    `
    )
    .join("");
  box.querySelectorAll(".session-item").forEach((btn) => {
    btn.addEventListener("click", () => loadSession(btn.dataset.sid));
  });
  box.querySelectorAll(".session-del-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteSession(btn.dataset.delSid);
    });
  });
}

async function loadSession(sessionId) {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!res.ok) return;
  const rec = await res.json();
  state.activeSessionId = rec.session_id;
  $("active-session-title").textContent = rec.title;
  renderMessages(rec.messages || []);
  await refreshSessions();
  switchMobilePane("pane-center");
}

function buildHighlightTerms(query, synonymsExpanded = []) {
  const raw = [];
  for (const tok of String(query || "").split(/[\s　、。,.?？!！/]+/)) {
    if (tok.length >= 2) raw.push(tok);
  }
  for (const h of synonymsExpanded || []) {
    if (h.canonical && h.canonical.length >= 2) raw.push(h.canonical);
    for (const ex of h.expanded || []) {
      if (ex && ex.length >= 2) raw.push(ex);
    }
  }
  return Array.from(new Set(raw))
    .sort((a, b) => b.length - a.length)
    .slice(0, 12);
}

function highlightText(text, terms) {
  let html = escapeHtml(text || "");
  if (!terms || !terms.length) return html;
  const escaped = terms.map((t) => escapeHtml(t).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).filter(Boolean);
  if (!escaped.length) return html;
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  return html.replace(re, "<mark>$1</mark>");
}

function renderFsaHitCardsHtml(items, startIndex, hlTerms) {
  return items
    .map((it, i) => {
      const n = startIndex + i;
      const uri = escapeHtml(it.uri);
      const caseTitle = escapeHtml(it.case_title || it.title || "");
      const refTag = it.target_ref ? `<span class="hit-ref">${escapeHtml(it.target_ref)}</span>` : "";
      const outcome = it.outcome_tag ? `<span class="hit-outcome">${escapeHtml(it.outcome_tag)}</span>` : "";
      const qText = highlightText(it.comment_snippet || "（コメント概要なし）", hlTerms);
      const aText = highlightText(it.answer_snippet || it.snippet || "", hlTerms);
      return `
        <article class="qa-hit-card" data-uri="${uri}" title="${caseTitle}">
          <div class="qa-hit-head">
            <span class="hit-num">#${n}</span>
            <span class="hit-date">${escapeHtml(it.date || "")}</span>
            ${outcome}
            <button type="button" class="uri-chip fsa_pc" data-uri="${uri}">${uri}</button>
            ${refTag}
          </div>
          <div class="qa-row qa-q">
            <span class="qa-badge q">Q</span>
            <div class="qa-text">${qText}</div>
          </div>
          <div class="qa-row qa-a">
            <span class="qa-badge a">A</span>
            <div class="qa-text">${aText}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderHanreiHitCardsHtml(items, startIndex, hlTerms) {
  return items
    .map((it, i) => {
      const n = startIndex + i;
      const uri = escapeHtml(it.uri);
      const snip = highlightText(it.snippet || "", hlTerms);
      const divTag = it.division ? `<span class="hit-outcome">${escapeHtml(it.division)}</span>` : "";
      const courtTag = it.court_level ? `<span class="hit-outcome">${escapeHtml(it.court_level)}</span>` : "";
      const resTag = it.result ? `<span class="hit-ref">${escapeHtml(it.result)}</span>` : "";
      return `
        <article class="qa-hit-card" data-uri="${uri}">
          <div class="qa-hit-head">
            <span class="hit-num">#${n}</span>
            <span class="hit-date">${escapeHtml(it.date || "")}</span>
            ${courtTag}${divTag}
            <button type="button" class="uri-chip hanrei" data-uri="${uri}">${uri}</button>
            ${resTag}
          </div>
          <div class="qa-hit-case" title="${escapeHtml(it.title)}">${escapeHtml(it.title)}</div>
          <div class="qa-row qa-a">
            <span class="qa-badge a">判旨</span>
            <div class="qa-text">${snip}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderLawCardsHtml(lawItems) {
  if (!lawItems || !lawItems.length) return "";
  return `
    <div class="hit-section-title">関連法令（e-Gov 法令API v2）</div>
    <div class="law-hit-list">
      ${lawItems
        .map((it) => {
          const uri = escapeHtml(it.uri);
          const up = it.upcoming_count ? `<span class="hit-warn">未施行改正 ${it.upcoming_count}件</span>` : "";
          return `
            <article class="qa-hit-card law-card" data-uri="${uri}">
              <div class="qa-hit-head">
                <button type="button" class="uri-chip law" data-uri="${uri}">${uri}</button>
                <span class="hit-date">施行日: ${escapeHtml(it.as_of || "?")}</span>
                ${up}
              </div>
              <div class="qa-law-title">${escapeHtml(it.title)}</div>
              <div class="qa-text muted-text">${escapeHtml(it.snippet || "")}</div>
            </article>
          `;
        })
        .join("")}
    </div>
  `;
}

function attachDirectSearchControls(card, msg) {
  const meta = msg.search_meta;
  if (!meta || !meta.query || msg.mode !== "direct") return;

  const dr = msg.direct_results || {};
  const ctrl = {
    query: meta.query,
    sort: meta.sort || "relevance",
    hlTerms: buildHighlightTerms(meta.query, dr.synonyms_expanded),
    fsaTotal: Number(meta.fsa_total || 0),
    fsaShown: Number(meta.fsa_shown || 0),
    hanreiTotal: Number(meta.hanrei_total || 0),
    hanreiShown: Number(meta.hanrei_shown || 0),
    loading: false,
  };

  // Top sort toolbar inside card
  const toolbar = document.createElement("div");
  toolbar.className = "result-toolbar";
  const bodyEl = card.querySelector(".msg-body");
  card.insertBefore(toolbar, bodyEl);

  // Extra appended items container + load-more footer
  const extraWrap = document.createElement("div");
  extraWrap.className = "extra-results-wrap";
  const loadMoreBar = document.createElement("div");
  loadMoreBar.className = "load-more-bar";
  card.appendChild(extraWrap);
  card.appendChild(loadMoreBar);

  const wireInteractive = (root) => {
    root.querySelectorAll(".qa-hit-card").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.closest("a")) return;
        document.querySelectorAll(".qa-hit-card.selected").forEach((x) => x.classList.remove("selected"));
        el.classList.add("selected");
        openViewer(el.dataset.uri);
      });
    });
    root.querySelectorAll(".uri-chip").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        openViewer(btn.dataset.uri);
      });
    });
  };

  const renderInitialDirectBody = (lawItems, fsaItems, hanItems, synHits) => {
    let html = "";
    if (synHits && synHits.length) {
      html += `<div class="syn-banner">シソーラス展開: ${synHits
        .map((h) => `<code>${escapeHtml(h.matched_in_query)}</code> → <strong>${escapeHtml(h.canonical)}</strong>`)
        .join(" / ")}</div>`;
    }
    html += renderLawCardsHtml(lawItems);
    if (fsaItems && fsaItems.length) {
      html += `<div class="hit-section-title">金融庁パブコメ Q&amp;A（全 ${ctrl.fsaTotal} 件 / クリックで右ペインに全文＆公式PDF）</div>`;
      html += `<div class="qa-hit-list" data-src="fsa_pc">${renderFsaHitCardsHtml(fsaItems, 1, ctrl.hlTerms)}</div>`;
    } else {
      html += `<div class="hit-section-title">金融庁パブコメ Q&amp;A</div><div class="muted-note">該当なし</div>`;
    }
    if (hanItems && hanItems.length) {
      html += `<div class="hit-section-title">関連判例（全 ${ctrl.hanreiTotal} 件）</div>`;
      html += `<div class="qa-hit-list" data-src="hanrei">${renderHanreiHitCardsHtml(hanItems, 1, ctrl.hlTerms)}</div>`;
    }
    bodyEl.innerHTML = html;
    wireInteractive(bodyEl);
  };

  if (msg.direct_results) {
    renderInitialDirectBody(dr.law || [], dr.fsa_pc || [], dr.hanrei || [], dr.synonyms_expanded || []);
  }

  const renderControls = () => {
    const fsaRem = Math.max(0, ctrl.fsaTotal - ctrl.fsaShown);
    const hanRem = Math.max(0, ctrl.hanreiTotal - ctrl.hanreiShown);
    const countSummary = [
      ctrl.fsaTotal ? `パブコメ ${ctrl.fsaShown} / ${ctrl.fsaTotal}件` : null,
      ctrl.hanreiTotal ? `判例 ${ctrl.hanreiShown} / ${ctrl.hanreiTotal}件` : null,
    ]
      .filter(Boolean)
      .join(" ・ ");

    toolbar.innerHTML = `
      <span>表示: <strong>${escapeHtml(countSummary || "0件")}</strong>（${escapeHtml(SORT_LABELS[ctrl.sort] || ctrl.sort)}）</span>
      <div class="toolbar-right">
        <div class="sort-pills">
          ${["relevance", "newest", "oldest"]
            .map(
              (s) =>
                `<button type="button" class="sort-pill ${ctrl.sort === s ? "active" : ""}" data-sort="${s}">${SORT_LABELS[s]}</button>`
            )
            .join("")}
        </div>
        <button type="button" class="sort-pill btn-top-jump" title="この回答の先頭へ戻る">↑ 先頭</button>
      </div>
    `;
    toolbar.querySelectorAll(".sort-pill[data-sort]").forEach((b) => {
      b.addEventListener("click", () => {
        if (ctrl.loading || b.dataset.sort === ctrl.sort) return;
        reloadSorted(b.dataset.sort);
      });
    });
    const topBtn = toolbar.querySelector(".btn-top-jump");
    if (topBtn) {
      topBtn.addEventListener("click", () => {
        card.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }

    if (fsaRem === 0 && hanRem === 0) {
      if (ctrl.fsaTotal > 0 || ctrl.hanreiTotal > 0) {
        loadMoreBar.style.display = "flex";
        loadMoreBar.innerHTML = `<span>✓ ヒット全件（${escapeHtml(countSummary)}）を表示済み</span>`;
      } else {
        loadMoreBar.style.display = "none";
      }
      return;
    }

    loadMoreBar.style.display = "flex";
    const btns = [];
    if (fsaRem > 0) {
      const nextN = Math.min(20, fsaRem);
      btns.push(
        `<button type="button" class="btn-more" data-src="fsa_pc" data-batch="${nextN}" ${ctrl.loading ? "disabled" : ""}>＋ パブコメをもっと見る（次${nextN}件 / 残${fsaRem}件）</button>`
      );
      if (fsaRem > 20) {
        const bulkN = Math.min(100, fsaRem);
        btns.push(
          `<button type="button" class="btn-more-sub" data-src="fsa_pc" data-batch="${bulkN}" ${ctrl.loading ? "disabled" : ""}>＋ ${bulkN}件まとめて展開</button>`
        );
      }
    }
    if (hanRem > 0) {
      const nextH = Math.min(20, hanRem);
      btns.push(
        `<button type="button" class="btn-more" data-src="hanrei" data-batch="${nextH}" ${ctrl.loading ? "disabled" : ""}>＋ 判例をもっと見る（次${nextH}件 / 残${hanRem}件）</button>`
      );
    }

    loadMoreBar.innerHTML = `
      <span>${escapeHtml(countSummary)}</span>
      <div class="load-more-actions">${btns.join("")}</div>
    `;
    loadMoreBar.querySelectorAll("button[data-src]").forEach((b) => {
      b.addEventListener("click", () => loadMore(b.dataset.src, Number(b.dataset.batch)));
    });
  };

  const loadMore = async (src, batch) => {
    if (ctrl.loading) return;
    ctrl.loading = true;
    renderControls();
    try {
      const offset = src === "fsa_pc" ? ctrl.fsaShown : ctrl.hanreiShown;
      const res = await fetch("/api/search/quick", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: ctrl.query,
          sources: [src],
          limit: batch,
          offset,
          sort: ctrl.sort,
        }),
      });
      const data = await res.json();
      const bucket = data.results?.[src] || {};
      const items = bucket.items || [];
      if (items.length) {
        let listEl = bodyEl.querySelector(`.qa-hit-list[data-src="${src}"]`) || extraWrap.querySelector(`.qa-hit-list[data-src="${src}"]`);
        if (!listEl) {
          listEl = document.createElement("div");
          listEl.className = "qa-hit-list";
          listEl.dataset.src = src;
          extraWrap.appendChild(listEl);
        }
        const frag = document.createElement("div");
        frag.innerHTML =
          src === "fsa_pc"
            ? renderFsaHitCardsHtml(items, offset + 1, ctrl.hlTerms)
            : renderHanreiHitCardsHtml(items, offset + 1, ctrl.hlTerms);
        while (frag.firstChild) {
          const node = frag.firstChild;
          listEl.appendChild(node);
          wireInteractive(node.parentElement === listEl ? node : listEl);
        }
        wireInteractive(listEl);
        if (src === "fsa_pc") {
          ctrl.fsaShown += items.length;
          if (typeof bucket.total === "number") ctrl.fsaTotal = bucket.total;
        } else {
          ctrl.hanreiShown += items.length;
          if (typeof bucket.total === "number") ctrl.hanreiTotal = bucket.total;
        }
      }
    } finally {
      ctrl.loading = false;
      renderControls();
    }
  };

  const reloadSorted = async (newSort) => {
    ctrl.loading = true;
    ctrl.sort = newSort;
    renderControls();
    try {
      const res = await fetch("/api/search/quick", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: ctrl.query,
          sources: ["fsa_pc", "law", "hanrei"],
          limit: 20,
          offset: 0,
          sort: newSort,
        }),
      });
      const data = await res.json();
      const lawItems = data.results?.law || [];
      const fsa = data.results?.fsa_pc || {};
      const han = data.results?.hanrei || {};
      const fsaItems = fsa.items || [];
      const hanItems = han.items || [];
      ctrl.fsaTotal = Number(fsa.total || 0);
      ctrl.fsaShown = fsaItems.length;
      ctrl.hanreiTotal = Number(han.total || 0);
      ctrl.hanreiShown = hanItems.length;
      extraWrap.innerHTML = "";
      renderInitialDirectBody(lawItems, fsaItems, hanItems, data.synonyms_expanded || []);
      card.scrollIntoView({ behavior: "smooth", block: "start" });
    } finally {
      ctrl.loading = false;
      renderControls();
    }
  };

  renderControls();
}

function appendMessageElement(msg) {
  const feed = $("chat-feed");
  const welcome = feed.querySelector(".welcome-box");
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
             <span class="thinking-summary-left">💭 推論プロセス（${msg.thought_text.length.toLocaleString()}文字）</span>
             <span class="thinking-summary-hint">クリックで展開</span>
           </summary>
           <div class="thinking-body">${escapeHtml(msg.thought_text)}</div>
         </details>`
      : "";
    card.innerHTML = `
      <div class="msg-role">
        <span>${msg.mode === "adk" ? "⑤ Google ADK 司令塔" : "⚡ 実データ調査エンジン"}</span>
        <span>${escapeHtml(formatLocalTime(msg.at))}</span>
      </div>
      ${thoughtHtml}
      <div class="msg-body">${isDirectCards ? "" : renderMarkdownWithCitations(msg.text)}</div>
      ${citesHtml ? `<div class="citation-bar">${citesHtml}</div>` : ""}
    `;
    attachDirectSearchControls(card, msg);
  }

  card.querySelectorAll(".uri-chip").forEach((btn) => {
    btn.addEventListener("click", () => openViewer(btn.dataset.uri));
  });

  feed.appendChild(card);
  renderMermaidDiagrams(card);
  if (msg.role === "assistant") {
    requestAnimationFrame(() => {
      card.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  } else {
    feed.scrollTop = feed.scrollHeight;
  }
}

function renderMessages(messages) {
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
  for (const m of messages) appendMessageElement(m);
}

async function openViewer(uri) {
  if (!uri) return;
  $("viewer-uri-pill").textContent = uri;
  $("viewer-body").innerHTML = `<div class="viewer-empty">実DB・e-Govから原文を読み込み中... (${escapeHtml(uri)})</div>`;
  switchMobilePane("pane-right");

  try {
    const res = await fetch(`/api/viewer/resolve?uri=${encodeURIComponent(uri)}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      $("viewer-body").innerHTML = `<div class="viewer-card"><strong>取得できませんでした</strong><p>${escapeHtml(err.detail || res.statusText)}</p></div>`;
      return;
    }
    const payload = await res.json();
    renderViewer(payload);
  } catch (e) {
    $("viewer-body").innerHTML = `<div class="viewer-card"><strong>通信エラー</strong><p>${escapeHtml(String(e))}</p></div>`;
  }
}

function renderViewer(payload) {
  const { uri, viewer_kind, data, extra } = payload;
  $("viewer-uri-pill").textContent = uri;
  const body = $("viewer-body");

  if (viewer_kind === "fsa_pc") {
    const links = [];
    if (data.source_url) {
      const pdfLabel = data.page_ref ? `原本ファイルを開く (${data.page_ref})` : "原本ファイルを開く";
      links.push(
        `<a class="ext-link-btn primary" href="${escapeHtml(data.source_url)}" target="_blank" rel="noopener noreferrer">📄 ${escapeHtml(pdfLabel)} ↗</a>`
      );
    }
    if (data.page_url) {
      links.push(
        `<a class="ext-link-btn" href="${escapeHtml(data.page_url)}" target="_blank" rel="noopener noreferrer">🔗 金融庁 公式公表ページ ↗</a>`
      );
    }
    const linksHtml = links.length ? `<div class="viewer-links">${links.join("")}</div>` : "";
    const locMeta = [data.section_heading, data.target_ref, data.orig_no ? `項番 ${data.orig_no}` : ""]
      .filter(Boolean)
      .join(" / ");

    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-fsa">金融庁パブコメ</span>
        <span class="badge">公表日: ${escapeHtml(data.as_of || "?")}</span>
        <span class="badge">区分: ${escapeHtml(data.outcome_tag || "?")}</span>
        <span class="badge">原本頁: ${escapeHtml(data.page_ref || "HTML")}</span>
      </div>
      ${linksHtml}
      ${locMeta ? `<div class="viewer-loc-note">📍 ${escapeHtml(locMeta)}</div>` : ""}
      <div class="viewer-card">
        <div class="viewer-card-label"><span>【コメントの概要】</span></div>
        <div class="viewer-text">${escapeHtml(data.comment_text || "")}</div>
      </div>
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>【金融庁の考え方】（原文ハイライト）</span><span>DB実在検証済</span></div>
        <div class="viewer-text">${escapeHtml(data.answer_text || "")}</div>
      </div>
    `;
    return;
  }

  if (viewer_kind === "law") {
    const egovUrl = data.law_id ? `https://laws.e-gov.go.jp/law/${encodeURIComponent(data.law_id)}` : "";
    const lawLinksHtml = egovUrl
      ? `<div class="viewer-links"><a class="ext-link-btn primary" href="${egovUrl}" target="_blank" rel="noopener noreferrer">🔗 e-Gov 法令検索（公式）で開く ↗</a></div>`
      : "";
    const upcoming = data.upcoming_amendments || [];
    const upHtml = upcoming.length
      ? `<div class="viewer-card">
           <div class="viewer-card-label"><span>⚠ 公布済み・未施行の改正 (${upcoming.length}件)</span></div>
           ${upcoming
             .slice(0, 4)
             .map(
               (u) => `<div style="margin-bottom:6px;font-size:12px;">
                 <strong>施行予定: ${escapeHtml(u.scheduled_enforcement_date || "?")}</strong><br/>
                 ${escapeHtml(u.amendment_law_title || "")}（${escapeHtml(u.amendment_law_num || "")}）
               </div>`
             )
             .join("")}
         </div>`
      : "";
    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.law_title)} ${escapeHtml(data.title || "")} ${escapeHtml(data.caption || "")}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-law">e-Gov 法令API v2</span>
        <span class="badge">施行日: ${escapeHtml(data.as_of || "?")}</span>
        <span class="badge badge-mono">${escapeHtml(data.law_id)}</span>
      </div>
      ${lawLinksHtml}
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>条文原文</span><span>現行施行版</span></div>
        <div class="viewer-text">${escapeHtml(data.full_text || JSON.stringify(data, null, 2))}</div>
      </div>
      ${upHtml}
    `;
    return;
  }

  // Hanrei viewer
  const cites = extra?.citations || {};
  const citedBy = (cites.cited_by || [])
    .slice(0, 5)
    .map(
      (c) =>
        `<button type="button" class="uri-chip hanrei" data-uri="hanrei:${escapeHtml(c.hanrei_id)}">${escapeHtml(c.short_name)} (${escapeHtml(c.hanrei_id)})</button>`
    )
    .join(" ");
  const hanreiLinksHtml = data.source_url
    ? `<div class="viewer-links"><a class="ext-link-btn primary" href="${escapeHtml(data.source_url)}" target="_blank" rel="noopener noreferrer">📄 裁判所 原本PDFを開く (${escapeHtml(data.page_ref || "p1")}) ↗</a></div>`
    : "";
  const hanreiLoc = [data.court_name, (data.case_numbers || []).join("・"), data.case_type, data.result]
    .filter(Boolean)
    .join(" / ");

  body.innerHTML = `
    <h3 class="viewer-title">${escapeHtml(data.title)}</h3>
    <div class="viewer-meta-grid">
      <span class="chip chip-gate">判例原文 (hanrei_DB)</span>
      ${data.division ? `<span class="badge">${escapeHtml(data.division)}</span>` : ""}
      <span class="badge">言渡日: ${escapeHtml(data.as_of || "?")}</span>
      <span class="badge">原本頁: ${escapeHtml(data.page_ref || "?")}</span>
    </div>
    ${hanreiLinksHtml}
    ${hanreiLoc ? `<div class="viewer-loc-note">📍 ${escapeHtml(hanreiLoc)}</div>` : ""}
    <div class="viewer-card highlight">
      <div class="viewer-card-label"><span>該当段落・前後文脈</span><span>原本一致検証済</span></div>
      <div class="viewer-text">${escapeHtml(data.full_text || "")}</div>
    </div>
    ${citedBy ? `<div class="viewer-card"><div class="viewer-card-label"><span>後続の引用判例（最高裁優先）</span></div><div class="citation-bar">${citedBy}</div></div>` : ""}
  `;
  body.querySelectorAll(".uri-chip").forEach((b) => b.addEventListener("click", () => openViewer(b.dataset.uri)));
}

async function sendQuery(text) {
  const q = text.trim();
  if (!q || state.busy) return;
  if (!state.activeSessionId) await createSession(q.slice(0, 28));

  state.busy = true;
  $("btn-send").disabled = true;
  $("chat-input").value = "";
  switchMobilePane("pane-center");

  appendMessageElement({ role: "user", text: q, at: new Date().toISOString() });

  const traceBar = $("step-trace-bar");
  traceBar.classList.remove("hidden");
  traceBar.innerHTML = `<div class="step-line">⏳ 調査を開始しています...</div>`;
  const pill = $("gate-status-pill");
  pill.className = "gate-pill";
  pill.textContent = "調査実行中...";

  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(state.activeSessionId)}/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: q, mode: state.mode, sort: state.sort }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    const stepMap = new Map();

    // Live ADK streaming card (thinking + answer)
    let liveCard = null;
    let liveThoughtText = "";
    let liveAnswerText = "";
    let thinkStartedAt = null;
    let thinkElapsedSec = null;
    let thinkTimer = null;
    let autoCollapsed = false;

    const ensureLiveCard = () => {
      if (liveCard) return liveCard;
      const feed = $("chat-feed");
      const welcome = feed.querySelector(".welcome-box");
      if (welcome) welcome.remove();
      liveCard = document.createElement("div");
      liveCard.className = "msg-card assistant streaming";
      liveCard.innerHTML = `
        <div class="msg-role">
          <span>⑤ Google ADK 司令塔（リアルタイム推論中）</span>
          <span class="live-clock">0.0s</span>
        </div>
        <details class="thinking-panel" open>
          <summary>
            <span class="thinking-summary-left"><span class="pulse-dot"></span><span class="thinking-label">推論プロセス...</span></span>
            <span class="thinking-summary-hint">折りたたみ可</span>
          </summary>
          <div class="thinking-body"></div>
        </details>
        <div class="msg-body live-answer-body"></div>
      `;
      feed.appendChild(liveCard);
      requestAnimationFrame(() => liveCard.scrollIntoView({ behavior: "smooth", block: "start" }));
      thinkStartedAt = performance.now();
      thinkTimer = setInterval(() => {
        if (!liveCard || !thinkStartedAt) return;
        const sec = ((performance.now() - thinkStartedAt) / 1000).toFixed(1);
        const clk = liveCard.querySelector(".live-clock");
        if (clk) clk.textContent = `${sec}s`;
        if (!autoCollapsed) {
          const lbl = liveCard.querySelector(".thinking-label");
          if (lbl) lbl.textContent = `推論中...（${sec}s・${liveThoughtText.length.toLocaleString()}文字）`;
        }
      }, 200);
      return liveCard;
    };

    const cleanupLiveTimer = () => {
      if (thinkTimer) {
        clearInterval(thinkTimer);
        thinkTimer = null;
      }
    };

    const redrawSteps = () => {
      traceBar.innerHTML = Array.from(stepMap.values())
        .map((st) => {
          const icon = st.status === "done" ? "✓" : st.status === "warning" ? "⚠" : "●";
          const lbl = escapeHtml(st.label);
          return `<div class="step-line ${escapeHtml(st.status)}" title="${lbl}"><span>${icon}</span><span>${lbl}</span></div>`;
        })
        .join("");
      traceBar.scrollTop = traceBar.scrollHeight;
    };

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
        const payload = JSON.parse(dataStr);

        if (evName === "step_update") {
          if (payload.step !== "orchestrator" && stepMap.has("orchestrator")) {
            stepMap.delete("orchestrator");
          }
          stepMap.set(payload.step, payload);
          redrawSteps();
        } else if (evName === "thought_delta") {
          const cardEl = ensureLiveCard();
          liveThoughtText += payload.delta || "";
          const tb = cardEl.querySelector(".thinking-body");
          if (tb) {
            tb.textContent = liveThoughtText;
            tb.scrollTop = tb.scrollHeight;
          }
        } else if (evName === "text_delta") {
          const cardEl = ensureLiveCard();
          if (!autoCollapsed) {
            autoCollapsed = true;
            thinkElapsedSec = thinkStartedAt ? ((performance.now() - thinkStartedAt) / 1000).toFixed(1) : "0.0";
            const det = cardEl.querySelector(".thinking-panel");
            if (det) {
              det.classList.add("done");
              det.open = false;
              const sum = det.querySelector(".thinking-summary-left");
              if (sum) {
                sum.innerHTML = `💭 推論プロセス完了（${thinkElapsedSec}s・${liveThoughtText.length.toLocaleString()}文字）`;
              }
            }
          }
          liveAnswerText += payload.delta || "";
          const ab = cardEl.querySelector(".live-answer-body");
          if (ab) {
            ab.innerHTML = renderMarkdownWithCitations(liveAnswerText, { allowMermaid: false }) + `<span class="live-cursor"></span>`;
          }
        } else if (evName === "assistant_message") {
          cleanupLiveTimer();
          if (liveCard) {
            liveCard.remove();
            liveCard = null;
          }
          if (!payload.thought_text && liveThoughtText) {
            payload.thought_text = liveThoughtText;
          }
          appendMessageElement(payload);
          if (payload.gate_status === "passed") {
            pill.className = "gate-pill passed";
            pill.textContent = "✓ 関所1 検証済";
          }
        } else if (evName === "viewer_suggest" && payload.uri) {
          openViewer(payload.uri);
        }
      }
    }
    cleanupLiveTimer();
    await refreshSessions();
  } catch (e) {
    appendMessageElement({ role: "assistant", text: `エラーが発生しました: ${String(e)}`, at: new Date().toISOString() });
  } finally {
    state.busy = false;
    $("btn-send").disabled = false;
  }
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
  $("btn-open-status").addEventListener("click", () => openStatusModal());
  $("btn-close-status").addEventListener("click", () => closeStatusModal());
  $("btn-refresh-status").addEventListener("click", () => fetchStatus());
  $("status-modal").addEventListener("click", (e) => {
    if (e.target === $("status-modal")) closeStatusModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeStatusModal();
  });
  $("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    renderMermaidDiagrams($("chat-feed"));
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  $("sort-select").addEventListener("change", (e) => {
    state.sort = e.target.value;
  });

  const openUriBtn = $("btn-open-uri");
  if (openUriBtn) {
    openUriBtn.addEventListener("click", () => openViewer($("direct-uri-input").value.trim()));
  }

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuery($("chat-input").value);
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
}

(async function boot() {
  initEvents();
  await Promise.all([fetchStatus(), refreshSessions()]);
  startDraftSession();
})();
