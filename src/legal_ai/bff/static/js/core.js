/* Antigravity-style 3-Pane Legal Workbench Frontend (Zero External CDN, Offline-Ready PWA) */

function _loadSavedWebSearchPrefs() {
  try {
    const raw = localStorage.getItem("legal_ai_web_search_prefs");
    const parsed = raw ? JSON.parse(raw) : {};
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

export function saveWebSearchPrefs() {
  try {
    localStorage.setItem("legal_ai_web_search_prefs", JSON.stringify(state.sessionWebSearch || {}));
  } catch {
    // ignore storage quota / private mode
  }
}

export const state = {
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
  sessionWebSearch: _loadSavedWebSearchPrefs(),
  liveRuns: new Map(), // sessionId -> { controller, steps: Map, thoughtText, answerText, startedAt, autoCollapsed, thinkElapsedSec }
  drafts: new Map(), // sessionId | "__new__" -> unsent textarea text
  sessionViewer: new Map(), // sessionId -> { kind: "uri", uri } | { kind: "draft", draft }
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

export async function promptLogin() {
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

export async function apiFetch(url, opts = {}) {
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

export const DRAFT_NEW_KEY = "__new__";
export const STORAGE_ACTIVE_SID = "local_legal_ai_active_sid";
export const STORAGE_THEME = "local_legal_ai_theme";
export const STORAGE_MODE = "local_legal_ai_mode";

export const GL_ROLE_LABELS = {
  checkpoints: "主な着眼点",
  supervision_method: "監督手法・対応",
  significance: "意義・基本",
  notes: "留意事項",
  appendix: "別紙",
  chapter: "章",
  topic: "節",
  section: "項",
};

export function showToast(message, kind = "info") {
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

export async function copyToClipboard(text, label = "コピーしました") {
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

export function autoResizeComposer() {
  const inp = $("chat-input");
  if (!inp) return;
  inp.style.height = "auto";
  inp.style.height = `${Math.min(Math.max(inp.scrollHeight, 44), 168)}px`;
}

export function saveCurrentDraft() {
  const inp = $("chat-input");
  if (!inp) return;
  const key = state.activeSessionId || DRAFT_NEW_KEY;
  if (inp.value) state.drafts.set(key, inp.value);
  else state.drafts.delete(key);
}

export function restoreDraftFor(sessionId) {
  const inp = $("chat-input");
  if (!inp) return;
  const key = sessionId || DRAFT_NEW_KEY;
  inp.value = state.drafts.get(key) || "";
  autoResizeComposer();
}

export function persistActiveSessionPointer(sessionId) {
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

export function getInitialSessionIdFromLocation() {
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

export const SORT_LABELS = {
  relevance: "関連度順",
  newest: "新しい順",
  oldest: "古い順",
};

export const $ = (id) => document.getElementById(id);

export function ico(name, extraClass = "") {
  const safe = String(name || "").replace(/[^a-z0-9_-]/gi, "");
  const cls = extraClass ? `ico ${extraClass}` : "ico";
  return `<svg class="${cls}" aria-hidden="true"><use href="/static/icons.svg#ico-${safe}"></use></svg>`;
}

export function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function formatLocalTime(isoStr) {
  if (!isoStr) return "";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr).slice(11, 16);
  return d.toLocaleTimeString("ja-JP", { hour: "2-digit", minute: "2-digit", hour12: false });
}

export function classifyUri(uri) {
  const scheme = String(uri || "").split(":", 1)[0].toLowerCase();
  if (scheme === "fsa_pc") return "fsa_pc";
  if (scheme === "fsa_gl") return "fsa_gl";
  if (scheme === "fsa_qa") return "fsa_qa";
  if (scheme === "reg_news") return "reg_news";
  if (scheme === "web") return "web";
  if (scheme === "hanrei") return "hanrei";
  return "law";
}

export function safeExternalUrl(url) {
  if (!url) return "";
  try {
    const parsed = new URL(String(url).trim());
    if (parsed.protocol !== "https:") return "";
    return parsed.href;
  } catch {
    return "";
  }
}


export function switchMobilePane(targetId) {
  document.querySelectorAll(".pane").forEach((p) => p.classList.remove("active-mobile"));
  const el = $(targetId);
  if (el) el.classList.add("active-mobile");
  document.querySelectorAll(".mobile-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.target === targetId);
  });
}

