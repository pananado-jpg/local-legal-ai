/* Antigravity-style 3-Pane Legal Workbench Frontend (Zero External CDN, Offline-Ready PWA) */

const state = {
  mode: "direct", // "direct" | "adk"
  sort: "relevance", // "relevance" | "newest" | "oldest"
  activeSessionId: null,
  activeUpdatedAt: null,
  activeMessageCount: 0,
  sessions: [],
  statusData: null,
  knownSchemes: ["law", "fsa_gl", "fsa_qa", "fsa_pc", "reg_news", "web", "hanrei"],
  webSearch: false,
  webSearchSupported: false,
  sessionWebSearch: {},
  liveRuns: new Map(), // sessionId -> { controller, steps: Map, thoughtText, answerText, startedAt, autoCollapsed, thinkElapsedSec }
  drafts: new Map(), // sessionId | "__new__" -> unsent textarea text
  unreadDone: new Set(), // background sessions that completed while viewing another session
  confirmDeleteSid: null,
  confirmDeleteTimer: null,
  uiClockTimer: null,
  syncPollTimer: null,
  lastViewerText: "",
  viewGen: 0,
  viewerGen: 0,
  creatingSession: false,
};

let authPromise = null;
let authEpoch = 0;

async function promptLogin() {
  const token = window.prompt("API認証トークン（LEGAL_AI_API_TOKEN）を入力してください:");
  if (!token || !token.trim()) {
    showToast("認証が必要です（401 Unauthorized）", "warn");
    return false;
  }
  const loginRes = await fetch("/api/auth/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: token.trim() }),
  });
  if (!loginRes.ok) {
    showToast("APIトークンが一致しません", "warn");
    return false;
  }
  authEpoch += 1;
  showToast("認証に成功しました", "ok");
  return true;
}

async function apiFetch(url, opts = {}) {
  const epoch = authEpoch;
  const res = await fetch(url, { credentials: "same-origin", ...opts });
  if (res.status !== 401) return res;
  if (authEpoch === epoch) {
    if (!authPromise) {
      authPromise = promptLogin().finally(() => {
        authPromise = null;
      });
    }
    if (!(await authPromise)) return res;
  }
  return await fetch(url, { credentials: "same-origin", ...opts });
}

const DRAFT_NEW_KEY = "__new__";
const STORAGE_ACTIVE_SID = "local_legal_ai_active_sid";
const STORAGE_THEME = "local_legal_ai_theme";
const STORAGE_MODE = "local_legal_ai_mode";
const STORAGE_WEB_SEARCH = "local_legal_ai_web_search";

function showToast(message, kind = "info") {
  const wrap = $("toast-container");
  if (!wrap) return;
  const el = document.createElement("div");
  el.className = `toast toast-${kind}`;
  el.textContent = message;
  wrap.appendChild(el);
  requestAnimationFrame(() => el.classList.add("show"));
  setTimeout(() => {
    el.classList.remove("show");
    setTimeout(() => el.remove(), 220);
  }, 2400);
}

async function copyToClipboard(text, label = "コピーしました") {
  const content = String(text || "").trim();
  if (!content) return;
  try {
    await navigator.clipboard.writeText(content);
    showToast(label, "ok");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = content;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(label, "ok");
  }
}

function autoResizeComposer() {
  const inp = $("chat-input");
  if (!inp) return;
  inp.style.height = "auto";
  inp.style.height = `${Math.min(Math.max(inp.scrollHeight, 44), 168)}px`;
}

function saveCurrentDraft() {
  const inp = $("chat-input");
  if (!inp) return;
  const key = state.activeSessionId || DRAFT_NEW_KEY;
  if (inp.value) state.drafts.set(key, inp.value);
  else state.drafts.delete(key);
}

function restoreDraftFor(sessionId) {
  const inp = $("chat-input");
  if (!inp) return;
  const key = sessionId || DRAFT_NEW_KEY;
  inp.value = state.drafts.get(key) || "";
  autoResizeComposer();
}

function persistActiveSessionPointer(sessionId) {
  try {
    if (sessionId) {
      sessionStorage.setItem(STORAGE_ACTIVE_SID, sessionId);
      if (location.hash !== `#s=${sessionId}`) {
        history.replaceState(null, "", `#s=${encodeURIComponent(sessionId)}`);
      }
    } else {
      sessionStorage.removeItem(STORAGE_ACTIVE_SID);
      if (location.hash) {
        history.replaceState(null, "", location.pathname + location.search);
      }
    }
  } catch {
    // ignore
  }
}

function getInitialSessionIdFromLocation() {
  const m = /^#s=(S-[0-9a-f]{8,32})$/.exec(location.hash || "");
  if (m) return m[1];
  try {
    const saved = sessionStorage.getItem(STORAGE_ACTIVE_SID);
    if (saved && /^S-[0-9a-f]{8,32}$/.test(saved)) return saved;
  } catch {
    // ignore
  }
  return null;
}

const SORT_LABELS = {
  relevance: "関連度順",
  newest: "新しい順",
  oldest: "古い順",
};

const $ = (id) => document.getElementById(id);

function ico(name, extraClass = "") {
  const safe = String(name || "").replace(/[^a-z0-9_-]/gi, "");
  const cls = extraClass ? `ico ${extraClass}` : "ico";
  return `<svg class="${cls}" aria-hidden="true"><use href="/static/icons.svg#ico-${safe}"></use></svg>`;
}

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
  const scheme = String(uri || "").split(":", 1)[0].toLowerCase();
  if (scheme === "fsa_pc") return "fsa_pc";
  if (scheme === "fsa_gl") return "fsa_gl";
  if (scheme === "fsa_qa") return "fsa_qa";
  if (scheme === "reg_news") return "reg_news";
  if (scheme === "web") return "web";
  if (scheme === "hanrei") return "hanrei";
  return "law";
}

function safeExternalUrl(url) {
  if (!url) return "";
  try {
    const parsed = new URL(String(url).trim());
    if (parsed.protocol !== "https:") return "";
    return parsed.href;
  } catch {
    return "";
  }
}

function sanitizeHtml(html) {
  const raw = String(html || "");
  if (window.DOMPurify && typeof window.DOMPurify.sanitize === "function") {
    return window.DOMPurify.sanitize(raw, {
      ALLOWED_TAGS: [
        "p", "br", "strong", "b", "em", "i", "u", "s", "del", "code", "pre",
        "blockquote", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
        "table", "thead", "tbody", "tr", "th", "td", "hr", "a", "span", "sup", "sub",
      ],
      ALLOWED_ATTR: ["href", "title", "colspan", "rowspan", "align"],
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
      ALLOWED_URI_REGEXP: /^https:\/\//i,
    });
  }
  return `<pre>${escapeHtml(raw)}</pre>`;
}

function getUriSchemePattern() {
  const schemes = (state.knownSchemes || ["law", "fsa_pc", "hanrei"])
    .map((s) => String(s).replace(/[^a-z0-9_]/gi, ""))
    .filter(Boolean);
  const alt = schemes.length ? schemes.join("|") : "law|fsa_pc|hanrei";
  return new RegExp(`\\[((?:${alt}):[^\\]\\s<"&']+)\\]`, "gi");
}

function replaceUnifiedUrisInDom(sanitizedHtml) {
  // M-1: Parse sanitized HTML via <template> and mutate ONLY text nodes / <code> nodes — NEVER regex-replace HTML attributes!
  const tpl = document.createElement("template");
  tpl.innerHTML = String(sanitizedHtml || "");
  const uriRe = getUriSchemePattern();

  // First replace standalone <code>[scheme:...]</code> elements
  tpl.content.querySelectorAll("code").forEach((codeEl) => {
    const txt = (codeEl.textContent || "").trim();
    const m = new RegExp(`^\\[((?:${(state.knownSchemes || ["law", "fsa_pc", "hanrei"]).join("|")}):[^\\]\\s<"&']+)\\]$`, "i").exec(txt);
    if (m) {
      const uri = m[1];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `uri-chip ${classifyUri(uri)}`;
      btn.dataset.uri = uri;
      btn.textContent = uri;
      codeEl.replaceWith(btn);
    }
  });

  // Then walk text nodes only (cannot break attribute values)
  const walker = document.createTreeWalker(tpl.content, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  let node;
  while ((node = walker.nextNode())) {
    if (node.parentElement && node.parentElement.closest("pre, code, button")) continue;
    if (uriRe.test(node.nodeValue || "")) {
      textNodes.push(node);
    }
    uriRe.lastIndex = 0;
  }

  for (const tNode of textNodes) {
    const text = tNode.nodeValue || "";
    const frag = document.createDocumentFragment();
    let lastIdx = 0;
    uriRe.lastIndex = 0;
    let m;
    while ((m = uriRe.exec(text)) !== null) {
      if (m.index > lastIdx) {
        frag.appendChild(document.createTextNode(text.slice(lastIdx, m.index)));
      }
      const uri = m[1];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `uri-chip ${classifyUri(uri)}`;
      btn.dataset.uri = uri;
      btn.textContent = uri;
      frag.appendChild(btn);
      lastIdx = m.index + m[0].length;
    }
    if (lastIdx < text.length) {
      frag.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
    tNode.replaceWith(frag);
  }
  return tpl.innerHTML;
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

  // 6. Convert unified URIs into interactive viewer chips safely on DOM text nodes ONLY (M-1)
  html = replaceUnifiedUrisInDom(html);

  // 7. Restore & render KaTeX math & Mermaid on DOM text nodes ONLY (M-1)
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
  const tpl2 = document.createElement("template");
  tpl2.innerHTML = html;
  const tokenRe = /@@(MATH_BLOCK|MATH_INLINE|MERMAID_BLOCK)_(\d+)@@/g;
  const walker2 = document.createTreeWalker(tpl2.content, NodeFilter.SHOW_TEXT);
  const placeholderNodes = [];
  let n2;
  while ((n2 = walker2.nextNode())) {
    if (tokenRe.test(n2.nodeValue || "")) placeholderNodes.push(n2);
    tokenRe.lastIndex = 0;
  }
  for (const tNode of placeholderNodes) {
    const text = tNode.nodeValue || "";
    const frag = document.createDocumentFragment();
    let last = 0;
    tokenRe.lastIndex = 0;
    let m;
    while ((m = tokenRe.exec(text)) !== null) {
      if (m.index > last) frag.appendChild(document.createTextNode(text.slice(last, m.index)));
      const kind = m[1];
      const idx = Number(m[2]);
      const holder = document.createElement("span");
      if (kind === "MATH_BLOCK") {
        holder.innerHTML = `<div class="math-block">${renderMath(mathBlocks[idx], true)}</div>`;
      } else if (kind === "MATH_INLINE") {
        holder.innerHTML = renderMath(mathInlines[idx], false);
      } else if (kind === "MERMAID_BLOCK") {
        const code = mermaidBlocks[idx] || "";
        const wrap = document.createElement("div");
        wrap.className = "mermaid-wrap";
        wrap.dataset.mermaidSrc = code;
        const inner = document.createElement("div");
        inner.className = "mermaid";
        inner.textContent = code;
        wrap.appendChild(inner);
        frag.appendChild(wrap);
        last = m.index + m[0].length;
        continue;
      }
      while (holder.firstChild) frag.appendChild(holder.firstChild);
      last = m.index + m[0].length;
    }
    if (last < text.length) frag.appendChild(document.createTextNode(text.slice(last)));
    tNode.replaceWith(frag);
  }

  return tpl2.innerHTML;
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
    securityLevel: "strict",
    suppressErrorRendering: true,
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
  updateWebSearchToggleUi();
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
  state.webSearch = Boolean(enabled);
  if (sid) {
    state.sessionWebSearch[sid] = state.webSearch;
  }
  updateWebSearchToggleUi();
}

function syncWebSearchForSession(sid) {
  // M8: Default every new session to OFF and isolate Web toggle per session (never leak ON across matters)
  state.webSearch = Boolean(sid && state.sessionWebSearch[sid]);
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

function startDraftSession() {
  state.viewGen += 1;
  saveCurrentDraft();
  // Never abort running background sessions when starting a new parallel session!
  state.activeSessionId = null;
  state.activeUpdatedAt = null;
  state.activeMessageCount = 0;
  persistActiveSessionPointer(null);
  syncWebSearchForSession(null);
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

const GL_ROLE_LABELS = {
  checkpoints: "主な着眼点",
  supervision_method: "監督手法・対応",
  significance: "意義・基本",
  notes: "留意事項",
  appendix: "別紙",
  chapter: "章",
  topic: "節",
  section: "項",
};

function renderFsaGlHitCardsHtml(items, startIndex, hlTerms) {
  return items
    .map((it, i) => {
      const n = startIndex + i;
      const uri = escapeHtml(it.uri);
      const roleLbl = GL_ROLE_LABELS[it.node_role] || it.node_role || "";
      const roleTag = roleLbl ? `<span class="hit-outcome">${escapeHtml(roleLbl)}</span>` : "";
      const docTag = it.short_title ? `<span class="hit-outcome">${escapeHtml(it.short_title)}</span>` : "";
      const pgTag = it.page_ref ? `<span class="hit-ref">${escapeHtml(it.page_ref)}</span>` : "";
      const crumb = highlightText(it.breadcrumb || it.title || "", hlTerms);
      const snip = highlightText(it.snippet || "", hlTerms);
      return `
        <article class="qa-hit-card" data-uri="${uri}" title="${escapeHtml(it.doc_title || it.title || "")}">
          <div class="qa-hit-head">
            <span class="hit-num">#${n}</span>
            ${docTag}
            ${roleTag}
            <button type="button" class="uri-chip fsa_gl" data-uri="${uri}">${uri}</button>
            ${pgTag}
          </div>
          <div class="gl-breadcrumb">${crumb}</div>
          <div class="qa-row qa-a">
            <span class="qa-badge gl">指針</span>
            <div class="qa-text">${snip}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderFsaQaHitCardsHtml(items, startIndex, hlTerms) {
  return items
    .map((it, i) => {
      const n = startIndex + i;
      const uri = escapeHtml(it.uri);
      const docTag = it.short_title ? `<span class="hit-outcome">${escapeHtml(it.short_title)}</span>` : "";
      const secTag = it.section_heading ? `<span class="hit-ref">${escapeHtml(it.section_heading)}</span>` : "";
      const qText = highlightText(it.question_snippet || "", hlTerms);
      const aText = highlightText(it.answer_snippet || it.snippet || "", hlTerms);
      return `
        <article class="qa-hit-card" data-uri="${uri}" title="${escapeHtml(it.doc_title || it.title || "")}">
          <div class="qa-hit-head">
            <span class="hit-num">#${n}</span>
            ${docTag}
            <span class="hit-date">${escapeHtml(it.orig_no || "")}</span>
            <button type="button" class="uri-chip fsa_qa" data-uri="${uri}">${uri}</button>
            ${secTag}
          </div>
          <div class="qa-row qa-q">
            <span class="qa-badge q">Q</span>
            <div class="qa-text">${qText}</div>
          </div>
          <div class="qa-row qa-a">
            <span class="qa-badge qa">A</span>
            <div class="qa-text">${aText}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderRegNewsHitCardsHtml(items, startIndex, hlTerms) {
  return items
    .map((it, i) => {
      const n = startIndex + i;
      const uri = escapeHtml(it.uri);
      const siteTag = it.site_name ? `<span class="hit-outcome">${escapeHtml(it.site_name)}</span>` : "";
      const catTag = it.category ? `<span class="hit-ref">${escapeHtml(it.category)}</span>` : "";
      const titleHtml = highlightText(it.title || "", hlTerms);
      const snipHtml = it.has_body ? highlightText(it.snippet || "", hlTerms) : "";
      return `
        <article class="qa-hit-card" data-uri="${uri}" title="${escapeHtml(it.title || "")}">
          <div class="qa-hit-head">
            <span class="hit-num">#${n}</span>
            <span class="hit-date">${escapeHtml(it.date || "")}</span>
            ${siteTag}
            <button type="button" class="uri-chip reg_news" data-uri="${uri}">${uri}</button>
            ${catTag}
          </div>
          <div class="hanrei-title">${titleHtml}</div>
          ${snipHtml ? `<div class="hanrei-snippet">${snipHtml}</div>` : ""}
        </article>
      `;
    })
    .join("");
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
    fsaGlAvailable: Boolean(meta.fsa_gl_available || dr.fsa_gl_available),
    fsaGlNote: meta.fsa_gl_note || dr.fsa_gl_note || "",
    fsaGlTotal: Number(meta.fsa_gl_total || 0),
    fsaGlShown: Number(meta.fsa_gl_shown || 0),
    fsaQaAvailable: Boolean(meta.fsa_qa_available || dr.fsa_qa_available),
    fsaQaNote: meta.fsa_qa_note || dr.fsa_qa_note || "",
    fsaQaTotal: Number(meta.fsa_qa_total || 0),
    fsaQaShown: Number(meta.fsa_qa_shown || 0),
    fsaAvailable: meta.fsa_available !== false && dr.fsa_available !== false,
    fsaNote: meta.fsa_note || dr.fsa_note || "",
    fsaTotal: Number(meta.fsa_total || 0),
    fsaShown: Number(meta.fsa_shown || 0),
    regNewsAvailable: Boolean(meta.reg_news_available || dr.reg_news_available),
    regNewsNote: meta.reg_news_note || dr.reg_news_note || "",
    regNewsTotal: Number(meta.reg_news_total || 0),
    regNewsShown: Number(meta.reg_news_shown || 0),
    hanreiAvailable: meta.hanrei_available !== false && dr.hanrei_available !== false,
    hanreiNote: meta.hanrei_note || dr.hanrei_note || "",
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

  const renderInitialDirectBody = (lawItems, glItems, qaItems, fsaItems, newsItems, hanItems, synHits) => {
    if (dr.query_too_short) {
      bodyEl.innerHTML = `<div class="muted-note">検索語が記号のみまたは短すぎるため未検索です。具体的なキーワードや法令名を入力してください。</div>`;
      return;
    }
    let html = "";
    if (synHits && synHits.length) {
      html += `<div class="syn-banner">シソーラス展開: ${synHits
        .map((h) => `<code>${escapeHtml(h.matched_in_query)}</code> → <strong>${escapeHtml(h.canonical)}</strong>`)
        .join(" / ")}</div>`;
    }
    html += renderLawCardsHtml(lawItems);
    if (!ctrl.fsaGlAvailable) {
      html += `<div class="hit-section-title">監督指針・ガイドライン</div><div class="db-warn-note with-ico">${ico("warn", "ico-xs")}<span>監督指針DB未接続（${escapeHtml(ctrl.fsaGlNote || "未配置")}）</span></div>`;
    } else if (glItems && glItems.length) {
      html += `<div class="hit-section-title">監督指針・ガイドライン（全 ${ctrl.fsaGlTotal} 件）</div>`;
      html += `<div class="qa-hit-list" data-src="fsa_gl">${renderFsaGlHitCardsHtml(glItems, 1, ctrl.hlTerms)}</div>`;
    }
    if (!ctrl.fsaQaAvailable) {
      html += `<div class="hit-section-title">金融庁公式 Q&amp;A / FAQ</div><div class="db-warn-note with-ico">${ico("warn", "ico-xs")}<span>公式Q&amp;A DB未接続（${escapeHtml(ctrl.fsaQaNote || "未配置")}）</span></div>`;
    } else if (qaItems && qaItems.length) {
      html += `<div class="hit-section-title">金融庁公式 Q&amp;A / FAQ（全 ${ctrl.fsaQaTotal} 件）</div>`;
      html += `<div class="qa-hit-list" data-src="fsa_qa">${renderFsaQaHitCardsHtml(qaItems, 1, ctrl.hlTerms)}</div>`;
    }
    if (!ctrl.fsaAvailable) {
      html += `<div class="hit-section-title">金融庁パブコメ Q&amp;A</div><div class="db-warn-note with-ico">${ico("warn", "ico-xs")}<span>データベース未接続（${escapeHtml(ctrl.fsaNote || "未配置")}）</span></div>`;
    } else if (fsaItems && fsaItems.length) {
      html += `<div class="hit-section-title">金融庁パブコメ Q&amp;A（全 ${ctrl.fsaTotal} 件）</div>`;
      html += `<div class="qa-hit-list" data-src="fsa_pc">${renderFsaHitCardsHtml(fsaItems, 1, ctrl.hlTerms)}</div>`;
    } else if (!glItems?.length && !qaItems?.length && !newsItems?.length && !hanItems?.length) {
      html += `<div class="hit-section-title">金融庁パブコメ Q&amp;A</div><div class="muted-note">該当なし</div>`;
    }
    if (ctrl.regNewsAvailable && newsItems && newsItems.length) {
      html += `<div class="hit-section-title">当局・SRO 新着公表資料（全 ${ctrl.regNewsTotal} 件）</div>`;
      html += `<div class="qa-hit-list" data-src="reg_news">${renderRegNewsHitCardsHtml(newsItems, 1, ctrl.hlTerms)}</div>`;
    }
    if (!ctrl.hanreiAvailable) {
      html += `<div class="hit-section-title">関連判例</div><div class="db-warn-note with-ico">${ico("warn", "ico-xs")}<span>判例DB未接続（${escapeHtml(ctrl.hanreiNote || "未配置")}）</span></div>`;
    } else if (hanItems && hanItems.length) {
      html += `<div class="hit-section-title">関連判例（全 ${ctrl.hanreiTotal} 件）</div>`;
      html += `<div class="qa-hit-list" data-src="hanrei">${renderHanreiHitCardsHtml(hanItems, 1, ctrl.hlTerms)}</div>`;
    }
    bodyEl.innerHTML = html;
  };

  if (msg.direct_results) {
    renderInitialDirectBody(
      dr.law || [],
      dr.fsa_gl || [],
      dr.fsa_qa || [],
      dr.fsa_pc || [],
      dr.reg_news || [],
      dr.hanrei || [],
      dr.synonyms_expanded || []
    );
  }

  const renderControls = () => {
    const glRem = Math.max(0, ctrl.fsaGlTotal - ctrl.fsaGlShown);
    const qaRem = Math.max(0, ctrl.fsaQaTotal - ctrl.fsaQaShown);
    const fsaRem = Math.max(0, ctrl.fsaTotal - ctrl.fsaShown);
    const newsRem = Math.max(0, ctrl.regNewsTotal - ctrl.regNewsShown);
    const hanRem = Math.max(0, ctrl.hanreiTotal - ctrl.hanreiShown);
    const countSummary = [
      ctrl.fsaGlTotal ? `監督指針 ${ctrl.fsaGlShown}/${ctrl.fsaGlTotal}` : null,
      ctrl.fsaQaTotal ? `公式Q&A ${ctrl.fsaQaShown}/${ctrl.fsaQaTotal}` : null,
      ctrl.fsaTotal ? `パブコメ ${ctrl.fsaShown}/${ctrl.fsaTotal}` : null,
      ctrl.regNewsTotal ? `当局新着 ${ctrl.regNewsShown}/${ctrl.regNewsTotal}` : null,
      ctrl.hanreiTotal ? `判例 ${ctrl.hanreiShown}/${ctrl.hanreiTotal}` : null,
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
        <button type="button" class="sort-pill btn-top-jump with-ico" title="先頭へ">${ico("up", "ico-xs")}<span>先頭</span></button>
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

    if (glRem === 0 && qaRem === 0 && fsaRem === 0 && newsRem === 0 && hanRem === 0) {
      if (ctrl.fsaGlTotal > 0 || ctrl.fsaQaTotal > 0 || ctrl.fsaTotal > 0 || ctrl.regNewsTotal > 0 || ctrl.hanreiTotal > 0) {
        loadMoreBar.style.display = "flex";
        loadMoreBar.innerHTML = `<span class="with-ico">${ico("check", "ico-xs")}<span>全件表示済み（${escapeHtml(countSummary)}）</span></span>`;
      } else {
        loadMoreBar.style.display = "none";
      }
      return;
    }

    loadMoreBar.style.display = "flex";
    const btns = [];
    if (glRem > 0) {
      const nextG = Math.min(20, glRem);
      btns.push(
        `<button type="button" class="btn-more" data-src="fsa_gl" data-batch="${nextG}" ${ctrl.loading ? "disabled" : ""}>＋ 監督指針をもっと見る（次${nextG}件 / 残${glRem}件）</button>`
      );
    }
    if (qaRem > 0) {
      const nextQ = Math.min(20, qaRem);
      btns.push(
        `<button type="button" class="btn-more" data-src="fsa_qa" data-batch="${nextQ}" ${ctrl.loading ? "disabled" : ""}>＋ 公式Q&amp;Aをもっと見る（次${nextQ}件 / 残${qaRem}件）</button>`
      );
    }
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
    if (newsRem > 0) {
      const nextR = Math.min(20, newsRem);
      btns.push(
        `<button type="button" class="btn-more" data-src="reg_news" data-batch="${nextR}" ${ctrl.loading ? "disabled" : ""}>＋ 当局新着をもっと見る（次${nextR}件 / 残${newsRem}件）</button>`
      );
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
      const offsetMap = {
        fsa_gl: ctrl.fsaGlShown,
        fsa_qa: ctrl.fsaQaShown,
        fsa_pc: ctrl.fsaShown,
        reg_news: ctrl.regNewsShown,
        hanrei: ctrl.hanreiShown,
      };
      const offset = offsetMap[src] || 0;
      const res = await apiFetch("/api/search/quick", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: ctrl.query,
          sources: [src],
          limit: batch,
          offset,
          sort: ctrl.sort,
          session_id: state.activeSessionId,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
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
        if (src === "fsa_gl") frag.innerHTML = renderFsaGlHitCardsHtml(items, offset + 1, ctrl.hlTerms);
        else if (src === "fsa_qa") frag.innerHTML = renderFsaQaHitCardsHtml(items, offset + 1, ctrl.hlTerms);
        else if (src === "fsa_pc") frag.innerHTML = renderFsaHitCardsHtml(items, offset + 1, ctrl.hlTerms);
        else if (src === "reg_news") frag.innerHTML = renderRegNewsHitCardsHtml(items, offset + 1, ctrl.hlTerms);
        else frag.innerHTML = renderHanreiHitCardsHtml(items, offset + 1, ctrl.hlTerms);
        while (frag.firstChild) {
          listEl.appendChild(frag.firstChild);
        }
        if (src === "fsa_gl") {
          ctrl.fsaGlShown += items.length;
          if (typeof bucket.total === "number") ctrl.fsaGlTotal = bucket.total;
        } else if (src === "fsa_qa") {
          ctrl.fsaQaShown += items.length;
          if (typeof bucket.total === "number") ctrl.fsaQaTotal = bucket.total;
        } else if (src === "fsa_pc") {
          ctrl.fsaShown += items.length;
          if (typeof bucket.total === "number") ctrl.fsaTotal = bucket.total;
        } else if (src === "reg_news") {
          ctrl.regNewsShown += items.length;
          if (typeof bucket.total === "number") ctrl.regNewsTotal = bucket.total;
        } else {
          ctrl.hanreiShown += items.length;
          if (typeof bucket.total === "number") ctrl.hanreiTotal = bucket.total;
        }
      }
    } catch {
      showToast("追加結果の読み込みに失敗しました", "warn");
    } finally {
      ctrl.loading = false;
      renderControls();
    }
  };

  const reloadSorted = async (newSort) => {
    ctrl.loading = true;
    renderControls();
    try {
      const res = await apiFetch("/api/search/quick", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: ctrl.query,
          sources: ["law", "fsa_gl", "fsa_qa", "fsa_pc", "reg_news", "hanrei"],
          limit: 15,
          offset: 0,
          sort: newSort,
          session_id: state.activeSessionId,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      ctrl.sort = newSort;
      const lawItems = data.results?.law || [];
      const gl = data.results?.fsa_gl || {};
      const qa = data.results?.fsa_qa || {};
      const fsa = data.results?.fsa_pc || {};
      const news = data.results?.reg_news || {};
      const han = data.results?.hanrei || {};
      const glItems = gl.items || [];
      const qaItems = qa.items || [];
      const fsaItems = fsa.items || [];
      const newsItems = news.items || [];
      const hanItems = han.items || [];
      ctrl.fsaGlAvailable = Boolean(gl.available);
      ctrl.fsaGlNote = gl.note || "";
      ctrl.fsaQaAvailable = Boolean(qa.available);
      ctrl.fsaQaNote = qa.note || "";
      ctrl.fsaAvailable = fsa.available !== false;
      ctrl.fsaNote = fsa.note || "";
      ctrl.regNewsAvailable = Boolean(news.available);
      ctrl.regNewsNote = news.note || "";
      ctrl.hanreiAvailable = han.available !== false;
      ctrl.hanreiNote = han.note || "";
      ctrl.fsaGlTotal = Number(gl.total || 0);
      ctrl.fsaGlShown = glItems.length;
      ctrl.fsaQaTotal = Number(qa.total || 0);
      ctrl.fsaQaShown = qaItems.length;
      ctrl.fsaTotal = Number(fsa.total || 0);
      ctrl.fsaShown = fsaItems.length;
      ctrl.regNewsTotal = Number(news.total || 0);
      ctrl.regNewsShown = newsItems.length;
      ctrl.hanreiTotal = Number(han.total || 0);
      ctrl.hanreiShown = hanItems.length;
      extraWrap.innerHTML = "";
      renderInitialDirectBody(lawItems, glItems, qaItems, fsaItems, newsItems, hanItems, data.synonyms_expanded || []);
      card.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch {
      showToast("並び替えの読み込みに失敗しました", "warn");
    } finally {
      ctrl.loading = false;
      renderControls();
    }
  };

  renderControls();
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

async function openViewer(uri) {
  if (!uri) return;
  const myViewerGen = ++state.viewerGen;
  $("viewer-uri-pill").textContent = uri;
  $("viewer-body").innerHTML = `<div class="viewer-empty">実DB・e-Govから原文を読み込み中... (${escapeHtml(uri)})</div>`;
  switchMobilePane("pane-right");

  try {
    const res = await apiFetch(`/api/viewer/resolve?uri=${encodeURIComponent(uri)}`, { cache: "no-store" });
    if (state.viewerGen !== myViewerGen) return;
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      $("viewer-body").innerHTML = `<div class="viewer-card"><strong>取得できませんでした</strong><p>${escapeHtml(err.detail || res.statusText)}</p></div>`;
      return;
    }
    const payload = await res.json();
    if (state.viewerGen !== myViewerGen) return;
    renderViewer(payload);
  } catch (e) {
    if (state.viewerGen !== myViewerGen) return;
    $("viewer-body").innerHTML = `<div class="viewer-card"><strong>通信エラー</strong><p>${escapeHtml(String(e))}</p></div>`;
  }
}

function renderViewer(payload) {
  const { uri, viewer_kind, data, extra } = payload;
  $("viewer-uri-pill").textContent = uri;
  const body = $("viewer-body");

  if (viewer_kind === "fsa_gl") {
    const links = [];
    const safeSrc = safeExternalUrl(data.source_url);
    const safePage = safeExternalUrl(data.page_url);
    if (safeSrc) {
      const pdfLabel = data.page_ref ? `原本PDF (${data.page_ref})` : "原本PDF";
      links.push(
        `<a class="ext-link-btn primary" href="${escapeHtml(safeSrc)}" target="_blank" rel="noopener noreferrer">${ico("pdf", "ico-xs")}<span>${escapeHtml(pdfLabel)}</span></a>`
      );
    }
    if (safePage) {
      links.push(
        `<a class="ext-link-btn" href="${escapeHtml(safePage)}" target="_blank" rel="noopener noreferrer">${ico("link", "ico-xs")}<span>金融庁 一覧ページ</span></a>`
      );
    }
    const linksHtml = links.length ? `<div class="viewer-links">${links.join("")}</div>` : "";
    const roleLbl = GL_ROLE_LABELS[data.node_role] || data.node_role || "";
    const parentBtn = data.parent_uid
      ? `<button type="button" class="uri-chip fsa_gl" data-uri="${escapeHtml(data.parent_uid)}">↑ 親セクション (${escapeHtml(data.parent_uid)})</button>`
      : "";
    const childBtns = (data.children || [])
      .slice(0, 12)
      .map(
        (c) =>
          `<button type="button" class="uri-chip fsa_gl" data-uri="${escapeHtml(c.uri)}">${escapeHtml(c.section_raw)} ${escapeHtml(c.heading).slice(0, 22)}</button>`
      )
      .join(" ");
    const navHtml =
      parentBtn || childBtns
        ? `<div class="viewer-card"><div class="viewer-card-label"><span>階層ナビゲーション</span></div><div class="citation-bar" style="margin-top:0;padding-top:0;border-top:none;">${parentBtn} ${childBtns}</div></div>`
        : "";
    const statuteBtns = (data.statute_refs || [])
      .filter((s) => s.law_id)
      .slice(0, 8)
      .map((s) => {
        const artPart = s.article ? `#${String(s.article).replace(/の/g, "-")}` : "";
        const luri = `law:${s.law_id}${artPart}`;
        return `<button type="button" class="uri-chip law" data-uri="${escapeHtml(luri)}">${escapeHtml(s.raw || s.law_title)}</button>`;
      })
      .join(" ");
    const statuteHtml = statuteBtns
      ? `<div class="viewer-card"><div class="viewer-card-label"><span>関連法令条文（クリックでe-Gov原文）</span></div><div class="citation-bar" style="margin-top:0;padding-top:0;border-top:none;">${statuteBtns}</div></div>`
      : "";

    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.doc_title || data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-gl with-ico">${ico("guideline", "ico-xs")}<span>監督指針・GL</span></span>
        ${roleLbl ? `<span class="badge">${escapeHtml(roleLbl)}</span>` : ""}
        <span class="badge">原本項番: ${escapeHtml(data.section_raw || "")}</span>
        ${data.as_of ? `<span class="badge">改訂日: ${escapeHtml(data.as_of)}</span>` : ""}
        <span class="badge">頁: ${escapeHtml(data.page_ref || "?")}</span>
      </div>
      ${linksHtml}
      ${data.breadcrumb ? `<div class="viewer-loc-note with-ico">${ico("pin", "ico-xs")}<span>${escapeHtml(data.breadcrumb)}</span></div>` : ""}
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>${escapeHtml(data.section_raw || "")} ${escapeHtml(data.heading || "")}</span><span>DB原文</span></div>
        <div class="viewer-text">${escapeHtml(data.body_raw || data.full_text || "")}</div>
      </div>
      ${navHtml}
      ${statuteHtml}
    `;
    body.querySelectorAll(".uri-chip").forEach((b) => b.addEventListener("click", () => openViewer(b.dataset.uri)));
    return;
  }

  if (viewer_kind === "web") {
    const safeSrc = safeExternalUrl(data.source_url);
    const linksHtml = safeSrc
      ? `<div class="viewer-links"><a class="ext-link-btn primary" href="${escapeHtml(safeSrc)}" target="_blank" rel="noopener noreferrer">${ico("link", "ico-xs")}<span>外部ページを開く</span></a></div>`
      : "";
    const bodyText = data.body_text || data.snippet || "";
    const bodyLabel = data.body_text
      ? `本文抜粋（${data.body_source === "pdf" ? "PDF抽出" : "HTML抽出"}）`
      : "検索スニペット";
    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-web with-ico">${ico("link", "ico-xs")}<span>${escapeHtml(data.tier_label || "Web参考情報")}</span></span>
        ${data.domain ? `<span class="badge">${escapeHtml(data.domain)}</span>` : ""}
        ${data.as_of ? `<span class="badge">日付: ${escapeHtml(data.as_of)}</span>` : ""}
      </div>
      ${linksHtml}
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>${escapeHtml(bodyLabel)}</span><span>Web参考情報</span></div>
        <div class="viewer-text">${escapeHtml(bodyText)}</div>
      </div>
    `;
    return;
  }

  if (viewer_kind === "reg_news") {
    const links = [];
    const safeSrc = safeExternalUrl(data.source_url);
    const safePage = safeExternalUrl(data.page_url);
    if (safeSrc) {
      const isPdf = safeSrc.toLowerCase().split("?")[0].endsWith(".pdf");
      links.push(
        `<a class="ext-link-btn primary" href="${escapeHtml(safeSrc)}" target="_blank" rel="noopener noreferrer">${ico(isPdf ? "pdf" : "link", "ico-xs")}<span>${isPdf ? "公式PDF原本を開く" : "公式公表ページを開く"}</span></a>`
      );
    }
    if (safePage && safePage !== safeSrc) {
      links.push(
        `<a class="ext-link-btn" href="${escapeHtml(safePage)}" target="_blank" rel="noopener noreferrer">${ico("link", "ico-xs")}<span>${escapeHtml(data.site_name || "公式サイト")}トップ</span></a>`
      );
    }
    const linksHtml = links.length ? `<div class="viewer-links">${links.join("")}</div>` : "";
    const bodyText = data.body_text || data.summary || "";
    const bodyBlock = bodyText
      ? `<div class="viewer-card highlight">
          <div class="viewer-card-label"><span>本文抜粋（${data.body_source === "pdf" ? "PDF抽出" : "HTML抽出"}）</span><span>DB収録</span></div>
          <div class="viewer-text">${escapeHtml(bodyText)}</div>
        </div>`
      : `<div class="viewer-card">
          <div class="viewer-card-label"><span>収録情報</span></div>
          <div class="viewer-text">見出し・公表日・公式URLを収録しています。本文の詳細は上の「公式公表ページを開く」からご確認ください。</div>
        </div>`;

    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-news with-ico">${ico("fsa", "ico-xs")}<span>${escapeHtml(data.site_name || data.site_id || "当局新着")}</span></span>
        ${data.category ? `<span class="badge">${escapeHtml(data.category)}</span>` : ""}
        <span class="badge">公表日: ${escapeHtml(data.as_of || "?")}</span>
      </div>
      ${linksHtml}
      ${bodyBlock}
    `;
    return;
  }

  if (viewer_kind === "fsa_qa") {
    const links = [];
    const safeSrc = safeExternalUrl(data.source_url);
    const safePage = safeExternalUrl(data.page_url);
    if (safeSrc) {
      const lbl = data.format === "xlsx" ? `原本Excel (${data.page_ref || ""})` : `原本PDF (${data.page_ref || ""})`;
      links.push(
        `<a class="ext-link-btn primary" href="${escapeHtml(safeSrc)}" target="_blank" rel="noopener noreferrer">${ico("pdf", "ico-xs")}<span>${escapeHtml(lbl)}</span></a>`
      );
    }
    if (safePage) {
      links.push(
        `<a class="ext-link-btn" href="${escapeHtml(safePage)}" target="_blank" rel="noopener noreferrer">${ico("link", "ico-xs")}<span>金融庁 掲載ページ</span></a>`
      );
    }
    const linksHtml = links.length ? `<div class="viewer-links">${links.join("")}</div>` : "";
    const locMeta = [data.section_heading, data.target_ref].filter(Boolean).join(" / ");

    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.doc_title || data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-qa with-ico">${ico("fsa", "ico-xs")}<span>金融庁公式 Q&amp;A</span></span>
        <span class="badge">${escapeHtml(data.orig_no || "")}</span>
        ${data.sector ? `<span class="badge">${escapeHtml(data.sector)}</span>` : ""}
        ${data.as_of ? `<span class="badge">改訂日: ${escapeHtml(data.as_of)}</span>` : ""}
        <span class="badge">${escapeHtml(data.page_ref || "")}</span>
      </div>
      ${linksHtml}
      ${locMeta ? `<div class="viewer-loc-note with-ico">${ico("pin", "ico-xs")}<span>${escapeHtml(locMeta)}</span></div>` : ""}
      <div class="viewer-card">
        <div class="viewer-card-label"><span>【質問】</span></div>
        <div class="viewer-text">${escapeHtml(data.question_text || "")}</div>
      </div>
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>【回答】（金融庁公式見解）</span><span>DB原文</span></div>
        <div class="viewer-text">${escapeHtml(data.answer_text || "")}</div>
      </div>
    `;
    return;
  }

  if (viewer_kind === "fsa_pc") {
    const links = [];
    const safeSrc = safeExternalUrl(data.source_url);
    const safePage = safeExternalUrl(data.page_url);
    if (safeSrc) {
      const pdfLabel = data.page_ref ? `原本ファイル (${data.page_ref})` : "原本ファイル";
      links.push(
        `<a class="ext-link-btn primary" href="${escapeHtml(safeSrc)}" target="_blank" rel="noopener noreferrer">${ico("pdf", "ico-xs")}<span>${escapeHtml(pdfLabel)}</span></a>`
      );
    }
    if (safePage) {
      links.push(
        `<a class="ext-link-btn" href="${escapeHtml(safePage)}" target="_blank" rel="noopener noreferrer">${ico("link", "ico-xs")}<span>金融庁 公式ページ</span></a>`
      );
    }
    const linksHtml = links.length ? `<div class="viewer-links">${links.join("")}</div>` : "";
    const locMeta = [data.section_heading, data.target_ref, data.orig_no ? `項番 ${data.orig_no}` : ""]
      .filter(Boolean)
      .join(" / ");

    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-fsa with-ico">${ico("fsa", "ico-xs")}<span>金融庁パブコメ</span></span>
        <span class="badge">公表日: ${escapeHtml(data.as_of || "?")}</span>
        <span class="badge">区分: ${escapeHtml(data.outcome_tag || "?")}</span>
        <span class="badge">原本頁: ${escapeHtml(data.page_ref || "HTML")}</span>
      </div>
      ${linksHtml}
      ${locMeta ? `<div class="viewer-loc-note with-ico">${ico("pin", "ico-xs")}<span>${escapeHtml(locMeta)}</span></div>` : ""}
      <div class="viewer-card">
        <div class="viewer-card-label"><span>【コメントの概要】</span></div>
        <div class="viewer-text">${escapeHtml(data.comment_text || "")}</div>
      </div>
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>【金融庁の考え方】</span><span>DB原文</span></div>
        <div class="viewer-text">${escapeHtml(data.answer_text || "")}</div>
      </div>
    `;
    return;
  }

  if (viewer_kind === "law") {
    const egovUrl = data.law_id ? `https://laws.e-gov.go.jp/law/${encodeURIComponent(data.law_id)}` : "";
    const lawLinksHtml = egovUrl
      ? `<div class="viewer-links"><a class="ext-link-btn primary" href="${egovUrl}" target="_blank" rel="noopener noreferrer">${ico("link", "ico-xs")}<span>e-Gov 法令検索</span></a></div>`
      : "";
    const lawVersionLabel = data.stale
      ? "ローカルキャッシュ版（通信不可）"
      : data.requested_as_of
        ? `時点指定版 (${data.requested_as_of})`
        : "現行施行版";
    const upcoming = data.upcoming_amendments || [];
    const upHtml = upcoming.length
      ? `<div class="viewer-card">
           <div class="viewer-card-label"><span class="with-ico">${ico("warn", "ico-xs")}<span>公布済み・未施行の改正 (${upcoming.length}件)</span></span></div>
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
    const blocks = Array.isArray(data.structured_blocks) ? data.structured_blocks : [];
    const totalParas = Number(data.paragraph_count || blocks.filter((b) => b.kind === "paragraph").length || 0);
    const hasMultiParas = totalParas >= 2;
    let lawBodyHtml = "";
    if (blocks.length) {
      const headParts = [];
      if (data.caption) headParts.push(`<span class="law-caption">${escapeHtml(data.caption)}</span>`);
      if (data.title) headParts.push(`<span class="law-art-num">${escapeHtml(data.title)}</span>`);
      const headHtml = headParts.length ? `<div class="law-art-head">${headParts.join(" ")}</div>` : "";
      let paraIdx = 0;
      const rowsHtml = blocks
        .map((blk) => {
          const depth = Math.min(Math.max(Number(blk.depth || 0), 0), 5);
          const kind = String(blk.kind || "paragraph").replace(/[^a-z0-9_-]/gi, "");
          let num = String(blk.num || "").trim();
          const txt = String(blk.text || "");
          if (kind === "paragraph") {
            paraIdx += 1;
            if (hasMultiParas) {
              num = (num || String(data.paragraph || paraIdx)).replace(/[０-９]/g, (c) =>
                String.fromCharCode(c.charCodeAt(0) - 0xfee0)
              );
            } else {
              num = "";
            }
          }
          if (kind === "table") {
            return `<div class="law-blk law-kind-table law-d-${depth}"><pre class="law-table-pre">${escapeHtml(txt)}</pre></div>`;
          }
          if (num) {
            return `<div class="law-blk law-kind-${kind} law-d-${depth} has-num"><span class="law-num">${escapeHtml(num)}</span><span class="law-txt">${escapeHtml(txt)}</span></div>`;
          }
          return `<div class="law-blk law-kind-${kind} law-d-${depth}"><span class="law-txt">${escapeHtml(txt)}</span></div>`;
        })
        .join("");
      lawBodyHtml = `<div class="law-article-body">${headHtml}${rowsHtml}</div>`;
    } else {
      lawBodyHtml = `<div class="viewer-text">${escapeHtml(data.full_text || JSON.stringify(data, null, 2))}</div>`;
    }
    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.law_title)} ${escapeHtml(data.title || "")} ${escapeHtml(data.caption || "")}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-law">e-Gov 法令API v2</span>
        <span class="badge">施行日: ${escapeHtml(data.as_of || "?")}</span>
        <span class="badge badge-mono">${escapeHtml(data.law_id)}</span>
      </div>
      ${lawLinksHtml}
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>条文原文</span><span>${escapeHtml(lawVersionLabel)}</span></div>
        ${lawBodyHtml}
      </div>
      ${upHtml}
    `;
    return;
  }

  // Hanrei viewer (explicit check so future schemes like fsa_gl use generic viewer — N-8)
  if (viewer_kind === "hanrei") {
    const cites = extra?.citations || {};
    const citedBy = (cites.cited_by || [])
      .slice(0, 5)
      .map(
        (c) =>
          `<button type="button" class="uri-chip hanrei" data-uri="hanrei:${escapeHtml(c.hanrei_id)}">${escapeHtml(c.short_name)} (${escapeHtml(c.hanrei_id)})</button>`
      )
      .join(" ");
    const safeHanreiSrc = safeExternalUrl(data.source_url);
    const hanreiLinksHtml = safeHanreiSrc
      ? `<div class="viewer-links"><a class="ext-link-btn primary" href="${escapeHtml(safeHanreiSrc)}" target="_blank" rel="noopener noreferrer">${ico("pdf", "ico-xs")}<span>裁判所 原本PDF (${escapeHtml(data.page_ref || "p1")})</span></a></div>`
      : "";
    const hanreiLoc = [data.court_name, (data.case_numbers || []).join("・"), data.case_type, data.result]
      .filter(Boolean)
      .join(" / ");

    body.innerHTML = `
      <h3 class="viewer-title">${escapeHtml(data.title)}</h3>
      <div class="viewer-meta-grid">
        <span class="chip chip-gate with-ico">${ico("hanrei", "ico-xs")}<span>判例原文</span></span>
        ${data.division ? `<span class="badge">${escapeHtml(data.division)}</span>` : ""}
        <span class="badge">言渡日: ${escapeHtml(data.as_of || "?")}</span>
        <span class="badge">原本頁: ${escapeHtml(data.page_ref || "?")}</span>
      </div>
      ${hanreiLinksHtml}
      ${hanreiLoc ? `<div class="viewer-loc-note with-ico">${ico("pin", "ico-xs")}<span>${escapeHtml(hanreiLoc)}</span></div>` : ""}
      <div class="viewer-card highlight">
        <div class="viewer-card-label"><span>該当段落・前後文脈</span><span>DB原文</span></div>
        <div class="viewer-text">${escapeHtml(data.full_text || "")}</div>
      </div>
      ${citedBy ? `<div class="viewer-card"><div class="viewer-card-label"><span>後続の引用判例（最高裁優先）</span></div><div class="citation-bar">${citedBy}</div></div>` : ""}
    `;
    body.querySelectorAll(".uri-chip").forEach((b) => b.addEventListener("click", () => openViewer(b.dataset.uri)));
    return;
  }

  // Generic Primary Source Viewer for extensible schemes (e.g. fsa_gl — N-8)
  const safeGenSrc = safeExternalUrl(data.source_url);
  const genericLink = safeGenSrc
    ? `<div class="viewer-links"><a class="ext-link-btn primary" href="${escapeHtml(safeGenSrc)}" target="_blank" rel="noopener noreferrer">${ico("pdf", "ico-xs")}<span>原本ファイル</span></a></div>`
    : "";
  body.innerHTML = `
    <h3 class="viewer-title">${escapeHtml(data.title || uri)}</h3>
    <div class="viewer-meta-grid">
      <span class="chip chip-law with-ico">${ico("guideline", "ico-xs")}<span>${escapeHtml(viewer_kind)}</span></span>
      ${data.as_of ? `<span class="badge">基準日: ${escapeHtml(data.as_of)}</span>` : ""}
      ${data.page_ref ? `<span class="badge">頁: ${escapeHtml(data.page_ref)}</span>` : ""}
    </div>
    ${genericLink}
    <div class="viewer-card highlight">
      <div class="viewer-card-label"><span>一次資料原文</span></div>
      <div class="viewer-text">${escapeHtml(data.full_text || "")}</div>
    </div>
  `;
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
        } else if (evName === "draft_ready" && payload) {
          if (isCurrent()) renderDraftViewer(payload);
        } else if (evName === "viewer_suggest" && payload.uri) {
          if (isCurrent()) openViewer(payload.uri);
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

  // H-C: 送信開始時に viewGen を進め、進行中の silent 再読込や新規作成中のセッション切替との混線を物理防止
  const startGen = ++state.viewGen;
  const reqMode = state.mode;
  const reqSort = state.sort;
  let streamSessionId = state.activeSessionId;

  if (!streamSessionId) {
    state.creatingSession = true;
    try {
      const rec = await createSession(q.slice(0, 28));
      streamSessionId = rec.session_id;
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

  const reqWebSearch = Boolean(state.webSearch && state.webSearchSupported && reqMode === "adk");
  if (streamSessionId) {
    state.sessionWebSearch[streamSessionId] = reqWebSearch;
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

function openDraftModal() {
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

function closeDraftModal() {
  const m = $("draft-modal");
  if (m) m.classList.add("hidden");
}

async function loadWritingTemplates() {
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

function renderDraftViewer(draft) {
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
  switchMobilePane("pane-right");
}

async function submitSessionDraft(e) {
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
