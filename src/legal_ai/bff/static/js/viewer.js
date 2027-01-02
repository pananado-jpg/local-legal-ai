/* Right-pane Evidence Viewer across all 7 primary & reference legal sources */
import { state, $, GL_ROLE_LABELS, ico, escapeHtml, safeExternalUrl, apiFetch, switchMobilePane } from "./core.js?v=41";

export function resetViewer() {
  state.viewerGen += 1;
  const pill = $("viewer-uri-pill");
  if (pill) pill.textContent = "—";
  const body = $("viewer-body");
  if (body) {
    body.innerHTML = `
      <div class="viewer-empty">
        <div class="viewer-empty-emblem" aria-hidden="true">${ico("doc", "ico-lg")}</div>
        <div class="viewer-empty-label">原文ビューワー</div>
      </div>
    `;
  }
}

export async function openViewer(uri, opts = {}) {
  if (!uri) return;
  const { switchMobile = true, sessionId = state.activeSessionId, record = true } = opts;
  if (record && sessionId) {
    state.sessionViewer.set(sessionId, { kind: "uri", uri });
  }
  const myViewerGen = ++state.viewerGen;
  $("viewer-uri-pill").textContent = uri;
  $("viewer-body").innerHTML = `<div class="viewer-empty">実DB・e-Govから原文を読み込み中... (${escapeHtml(uri)})</div>`;
  if (switchMobile) switchMobilePane("pane-right");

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

export function renderViewer(payload) {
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

