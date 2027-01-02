/* Markdown, KaTeX, Mermaid, and Unified Legal URI chip rendering */
import { state, escapeHtml, classifyUri } from "./core.js?v=38";

export function sanitizeHtml(html) {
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

export function getUriSchemePattern() {
  const schemes = (state.knownSchemes || ["law", "fsa_pc", "hanrei"])
    .map((s) => String(s).replace(/[^a-z0-9_]/gi, ""))
    .filter(Boolean);
  const alt = schemes.length ? schemes.join("|") : "law|fsa_pc|hanrei";
  return new RegExp(`\\[((?:${alt}):[^\\]\\s<"&']+)\\]`, "gi");
}

export function replaceUnifiedUrisInDom(sanitizedHtml) {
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

export function fallbackMarkdown(mdText) {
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

export function renderMarkdownWithCitations(mdText, opts = {}) {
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
export async function renderMermaidDiagrams(rootEl) {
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

