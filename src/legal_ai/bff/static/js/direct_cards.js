/* Direct 0.1s cross-DB hit cards, highlighting, and inline filter/sort/pagination controls */
import { state, SORT_LABELS, ico, escapeHtml, apiFetch, showToast } from "./core.js?v=35";
import { openViewer } from "./viewer.js?v=35";

export function buildHighlightTerms(query, synonymsExpanded = []) {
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

export function highlightText(text, terms) {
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

export function renderFsaGlHitCardsHtml(items, startIndex, hlTerms) {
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

export function renderFsaQaHitCardsHtml(items, startIndex, hlTerms) {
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

export function renderRegNewsHitCardsHtml(items, startIndex, hlTerms) {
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

export function renderFsaHitCardsHtml(items, startIndex, hlTerms) {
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

export function renderHanreiHitCardsHtml(items, startIndex, hlTerms) {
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

export function renderLawCardsHtml(lawItems) {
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

export function attachDirectSearchControls(card, msg) {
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

