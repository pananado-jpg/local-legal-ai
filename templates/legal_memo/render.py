"""Deterministic Legal Memorandum (.docx) renderer for the `legal_memo` template.

Design:
- Font: ＭＳ Ｐ明朝 unified across body, headings, tables, and footnotes.
- Header: LEGAL MEMORANDUM banner + Title + To / From / Date metadata block (no 御中/拝啓/敬具).
- Numbering: 4-level automatic numbering with subheadings and hanging indents:
    Level 1: 1. <Heading>
    Level 2: (1) <Subheading>
    Level 3: (i) <Subheading>
    Level 4: (a) <Subheading>
- Citations & statutory references: ALL moved to real Word page-bottom footnotes (word/footnotes.xml)
  with superscript markers in the body prose.
"""

from __future__ import annotations

import datetime as dt
import pathlib
import re
from collections.abc import Callable
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt, RGBColor

from legal_ai.mcp_gateway.uri import KNOWN_URI_RE
from legal_ai.schemas.legal_memo import (
    CitationRef,
    LegalMemoDocument,
    MemoParagraph,
    MemoSection,
)
from legal_ai.writing.docx_footnotes import FootnoteManager, sanitize_xml_text

FONT_NAME = "ＭＳ Ｐ明朝"
NAVY = RGBColor(0x1B, 0x36, 0x5D)
INK = RGBColor(0x1F, 0x23, 0x28)
MUTED = RGBColor(0x57, 0x60, 0x6A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

_INLINE_BRACKET_URI_RE = re.compile(
    r"(?:\[|【)\s*((?:law|fsa_gl|fsa_qa|fsa_pc|reg_news|web|hanrei):[^\]】\s,`」>]+)\s*(?:\]|】)",
    re.IGNORECASE,
)
_KNOWN_URI_BODY = KNOWN_URI_RE.pattern.removeprefix("(?i)")
_COMBINED_INLINE_URI_RE = re.compile(
    f"(?:{_INLINE_BRACKET_URI_RE.pattern})|(?:({_KNOWN_URI_BODY}))",
    re.IGNORECASE,
)
# M6: 小数点(3.5%ルール)や略語((TOB) 規制)を誤削除しない厳密な見出し番号除去パターン
_LEADING_NUM_RE = re.compile(
    r"^(?:"
    r"[0-9０-９]+(?:\.(?!\d)|[．、\)）])\s*"
    r"|[\(（](?:[0-9０-９]+|[ivx]{1,4}|[a-z])[\)）]\s*"
    r")"
)
_INTERNAL_ID_SUFFIX_RE = re.compile(
    r"\s*[\(（](?:(?:P\d+#Q\d+)|(?:H\d+(?:#\d+)?)|(?:(?:law|fsa_gl|fsa_qa|fsa_pc|reg_news|web|hanrei):[^\)）]+))[\)）]\s*$",
    re.IGNORECASE,
)


def _strip_internal_ids(text: str) -> str:
    """Strip internal DB/URI identifiers (e.g. '(P0001298#Q069)') from client-facing citation titles."""
    return _INTERNAL_ID_SUFFIX_RE.sub("", (text or "").strip()).strip()


def _to_roman_lower(n: int) -> str:
    vals = [
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ]
    out: list[str] = []
    rem = max(1, n)
    for v, sym in vals:
        while rem >= v:
            out.append(sym)
            rem -= v
    return "".join(out)


def _to_alpha_lower(n: int) -> str:
    if n <= 0:
        return "a"
    out: list[str] = []
    x = n
    while x > 0:
        x -= 1
        out.append(chr(ord("a") + (x % 26)))
        x //= 26
    return "".join(reversed(out))


def _level_marker(depth: int, index_1: int) -> str:
    if depth == 0:
        return f"{index_1}."
    if depth == 1:
        return f"({index_1})"
    if depth == 2:
        return f"({_to_roman_lower(index_1)})"
    return f"({_to_alpha_lower(index_1)})"


def _strip_duplicate_prefix(heading: str) -> str:
    return _LEADING_NUM_RE.sub("", (heading or "").strip()).strip()


def _style_run(
    run: Any,
    *,
    size_pt: float = 10.5,
    bold: bool = False,
    color: RGBColor = INK,
    font_name: str = FONT_NAME,
) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:cs"), font_name)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (
        ("top", top),
        ("bottom", bottom),
        ("left", left),
        ("right", right),
    ):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))


def _set_paragraph_bottom_border(paragraph: Any, color_hex: str = "C5D1DF", size_eighths: int = 6) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = parse_xml(
        f"<w:pBdr {nsdecls('w')}>"
        f'  <w:bottom w:val="single" w:sz="{size_eighths}" w:space="3" w:color="{color_hex}"/>'
        f"</w:pBdr>"
    )
    ppr.append(pbdr)


def _set_table_row_props(row: Any, *, is_header: bool = False) -> None:
    """Prevent awkward mid-row page splits (`w:cantSplit`) and repeat header rows across pages (`w:tblHeader`)."""
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))
    if is_header:
        tr_pr.append(OxmlElement("w:tblHeader"))


def _set_table_borders(
    table: Any,
    *,
    outer_color: str = "1B365D",
    inner_color: str = "D0D7DE",
    horizontal_only: bool = False,
) -> None:
    tbl_pr = table._tbl.tblPr
    v_spec = (
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        if horizontal_only
        else f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
    )
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        f'  <w:top w:val="single" w:sz="10" w:space="0" w:color="{outer_color}"/>'
        f'  <w:bottom w:val="single" w:sz="10" w:space="0" w:color="{outer_color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
        f"  {v_spec}"
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _add_page_number_footer(doc: Document) -> None:
    """Add subtle centered page number (- 1 / N -) to page footer."""
    section = doc.sections[0]
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)

    def _add_field(field_name: str) -> None:
        r_begin = p.add_run()
        _style_run(r_begin, size_pt=8.5, color=MUTED)
        fld1 = OxmlElement("w:fldChar")
        fld1.set(qn("w:fldCharType"), "begin")
        r_begin._r.append(fld1)

        r_instr = p.add_run()
        _style_run(r_instr, size_pt=8.5, color=MUTED)
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_name} "
        r_instr._r.append(instr)

        r_sep = p.add_run()
        _style_run(r_sep, size_pt=8.5, color=MUTED)
        fld2 = OxmlElement("w:fldChar")
        fld2.set(qn("w:fldCharType"), "separate")
        r_sep._r.append(fld2)

        r_end = p.add_run()
        _style_run(r_end, size_pt=8.5, color=MUTED)
        fld3 = OxmlElement("w:fldChar")
        fld3.set(qn("w:fldCharType"), "end")
        r_end._r.append(fld3)

    r_l = p.add_run("- ")
    _style_run(r_l, size_pt=8.5, color=MUTED)
    _add_field("PAGE")
    r_m = p.add_run(" / ")
    _style_run(r_m, size_pt=8.5, color=MUTED)
    _add_field("NUMPAGES")
    r_r = p.add_run(" -")
    _style_run(r_r, size_pt=8.5, color=MUTED)


def build_base_template_docx(output_path: pathlib.Path) -> None:
    """Reproducibly build `template.docx` (A4, 25mm margins, ＭＳ Ｐ明朝 Normal style, page numbers)."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(24)
    sec.bottom_margin = Mm(24)
    sec.left_margin = Mm(25)
    sec.right_margin = Mm(25)
    sec.footer_distance = Mm(12)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), FONT_NAME)

    _add_page_number_footer(doc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


_WEB_TITLE_PDF_PREFIX_RE = re.compile(r"^(?:(?:\[PDF\]|\(PDF\)|【PDF】)\s*|PDF\s+)+", re.IGNORECASE)
_REDUNDANT_WEB_NOTE_RE = re.compile(
    r"^(?:(?:Web|ウェブ)?参考情報|参考資料|参考情報としてのみ参照|金融庁公表資料の参考情報|制度解説の参考情報|提出に関する参考情報)$"
)


def _clean_web_title(raw_title: str) -> str:
    s = _strip_internal_ids(raw_title or "")
    s = _WEB_TITLE_PDF_PREFIX_RE.sub("", s).strip()
    s = re.sub(r"\s+", " ", s).strip()
    return s or "Web資料"


def _format_footnote_text(
    cite: CitationRef,
    authority_resolver: Callable[[str], dict[str, Any]] | None,
    *,
    first_seen_uris: dict[str, tuple[int, str]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a CitationRef into formal Japanese legal footnote text + structured metadata.

    Strictly 1 source per footnote:
      - First occurrence: full bibliographic citation + source URL.
      - Subsequent occurrences (`uri in first_seen_uris`): concise `前掲注N` (or `前掲注N（補足）`
        when a distinct pinpoint note exists), NEVER repeating the source title or URL so the reader
        can immediately see how many distinct sources exist and where each original citation lives.
    """
    uri = (cite.uri or "").strip() or None
    meta: dict[str, Any] = {
        "uri": uri,
        "source_type": uri.split(":", 1)[0] if uri and ":" in uri else None,
        "title": cite.label or uri or "",
        "source_url": None,
        "resolved": False,
    }
    if uri and first_seen_uris and uri in first_seen_uris:
        first_id, short_title = first_seen_uris[uri]
        meta["title"] = short_title
        note_clean = _strip_internal_ids(cite.note.strip()) if (cite.note and cite.note.strip()) else ""
        # Suppress redundant boilerplate notes ("参考情報" etc.) and title-echo notes
        if note_clean and (note_clean in short_title or _REDUNDANT_WEB_NOTE_RE.match(note_clean)):
            note_clean = ""
        body_fn = f"前掲注{first_id}（{note_clean}）" if note_clean else f"前掲注{first_id}"
        meta["citation_text"] = body_fn
        return body_fn, meta

    parts: list[str] = []

    if uri and authority_resolver is not None:
        doc = authority_resolver(uri) or {}
        if doc.get("found"):
            meta["resolved"] = True
            src_type = doc.get("source_type") or meta["source_type"]
            meta["source_type"] = src_type
            meta["source_url"] = doc.get("source_url") or doc.get("page_url")
            if src_type == "law":
                law_title = doc.get("law_title") or ""
                art_title = doc.get("title") or ""
                para = f"第{doc['paragraph']}項" if doc.get("paragraph") else ""
                cap = doc.get("caption") or ""
                head = f"{law_title}{art_title}{para}{cap}".strip()
                as_of = f"（施行日：{doc['as_of']}）" if doc.get("as_of") else ""
                meta["title"] = head or uri
                parts.append(f"{head}{as_of}")
                if doc.get("law_id"):
                    meta["source_url"] = f"https://laws.e-gov.go.jp/law/{doc['law_id']}"
            elif src_type == "fsa_gl":
                doc_title = doc.get("doc_title") or doc.get("short_title") or ""
                sec_raw = doc.get("section_raw") or ""
                heading = doc.get("heading") or ""
                pg = f"、{doc['page_ref']}" if doc.get("page_ref") else ""
                as_of = f"改訂日：{doc['as_of']}" if doc.get("as_of") else ""
                tail = f"（{as_of}{pg}）" if (as_of or pg) else ""
                label = f"金融庁「{doc_title}」{sec_raw} {heading}".strip()
                meta["title"] = label
                parts.append(f"{label}{tail}")
            elif src_type == "fsa_qa":
                doc_title = doc.get("doc_title") or doc.get("short_title") or ""
                orig_no = doc.get("orig_no") or ""
                pg = f"、{doc['page_ref']}" if doc.get("page_ref") else ""
                as_of = f"改訂日：{doc['as_of']}" if doc.get("as_of") else ""
                tail = f"（{as_of}{pg}）" if (as_of or pg) else ""
                label = f"金融庁「{doc_title}」{orig_no}".strip()
                meta["title"] = label
                parts.append(f"{label}{tail}")
            elif src_type == "fsa_pc":
                raw_title = _strip_internal_ids(str(doc.get("title") or ""))
                title = raw_title or "金融庁パブリックコメント回答"
                as_of = f"公表日：{doc['as_of']}" if doc.get("as_of") else ""
                pg = f"、{doc['page_ref']}" if doc.get("page_ref") else ""
                tail = f"（{as_of}{pg}）" if (as_of or pg) else ""
                meta["title"] = title
                parts.append(f"金融庁パブコメ回答「{title}」{tail}")
            elif src_type == "reg_news":
                site_name = str(doc.get("site_name") or "").strip()
                title = _strip_internal_ids(str(doc.get("title") or "")) or "公表資料"
                as_of = f"（公表日：{doc['as_of']}）" if doc.get("as_of") else ""
                label = f"{site_name}「{title}」" if site_name else f"「{title}」"
                meta["title"] = label
                parts.append(f"{label}{as_of}")
            elif src_type == "web":
                # R9-M3: Put domain first so web provenance survives [:48] shortening in 前掲注 without ugly 【公的機関Web】 brackets
                domain = str(doc.get("domain") or "").strip() or "外部Web"
                title = _clean_web_title(str(doc.get("title") or ""))
                label = f"{domain}「{title}」"
                meta["title"] = label
                parts.append(label)
            elif src_type == "hanrei":
                title = _strip_internal_ids(str(doc.get("title") or "")) or "裁判例"
                as_of = f"言渡日：{doc['as_of']}" if doc.get("as_of") else ""
                pg = f"、{doc['page_ref']}" if doc.get("page_ref") else ""
                tail = f"（{as_of}{pg}）" if (as_of or pg) else ""
                meta["title"] = title
                parts.append(f"{title}{tail}")
            else:
                title = _strip_internal_ids(str(doc.get("title") or "")) or uri
                meta["title"] = title
                parts.append(title)

    if not parts:
        if cite.label:
            parts.append(f"【未確認】{cite.label.strip()}")
        elif uri:
            parts.append(f"【未確認】{uri}")

    if cite.note and cite.note.strip():
        note_clean = _strip_internal_ids(cite.note.strip())
        # R9-L2: Suppress boilerplate filler notes across all source types (not just web)
        if note_clean and not _REDUNDANT_WEB_NOTE_RE.match(note_clean):
            parts.append(note_clean)

    # Never print internal URI hashes in footnotes; source_url is rendered as a clickable OOXML hyperlink
    body_fn = " ".join(p for p in parts if p).strip()
    meta["citation_text"] = body_fn
    return body_fn, meta


def _render_inline_text_with_footnotes(
    p: Any,
    raw_text: str,
    fn_mgr: FootnoteManager,
    footnotes_log: list[dict[str, Any]],
    authority_resolver: Callable[[str], dict[str, Any]] | None,
    *,
    first_seen_uris: dict[str, tuple[int, str]] | None = None,
    size_pt: float = 10.5,
    bold: bool = False,
    color: RGBColor = INK,
) -> str:
    """M8: Render any string (table cell, caption, heading, missing_field) into paragraph `p`,
    automatically converting inline `[scheme:...]` or bare known URIs into native OOXML footnotes.
    Returns clean Markdown preview text with `[^N]` markers.
    """
    text = sanitize_xml_text(raw_text or "")
    md_parts: list[str] = []
    last_pos = 0
    prev_was_fn = False
    for m in _COMBINED_INLINE_URI_RE.finditer(text):
        seg = text[last_pos : m.start()]
        if seg:
            _style_run(p.add_run(seg), size_pt=size_pt, bold=bold, color=color)
            md_parts.append(seg)
            prev_was_fn = False
        uri_tok = (m.group(1) or m.group(2) or "").rstrip(".,、。の")
        if uri_tok:
            fn_txt, meta = _format_footnote_text(
                CitationRef(uri=uri_tok),
                authority_resolver,
                first_seen_uris=first_seen_uris,
            )
            fn_id = fn_mgr.add_reference(
                p,
                fn_txt,
                url=meta.get("source_url"),
                add_separator=prev_was_fn,
            )
            if first_seen_uris is not None and meta.get("resolved") and uri_tok not in first_seen_uris:
                first_seen_uris[uri_tok] = (
                    fn_id,
                    str(meta.get("title") or uri_tok)[:48],
                )
            prev_was_fn = True
            footnotes_log.append({"index": fn_id, **meta})
            md_parts.append(f"[^{fn_id}]")
        last_pos = m.end()
    tail = text[last_pos:]
    if tail:
        _style_run(p.add_run(tail), size_pt=size_pt, bold=bold, color=color)
        md_parts.append(tail)
    return "".join(md_parts)


def _render_paragraph_with_footnotes(
    doc: Document,
    fn_mgr: FootnoteManager,
    footnotes_log: list[dict[str, Any]],
    mp: MemoParagraph,
    *,
    left_indent_pt: float,
    hanging_pt: float = 0.0,
    prefix: str = "",
    authority_resolver: Callable[[str], dict[str, Any]] | None,
    first_seen_uris: dict[str, tuple[int, str]] | None = None,
    dedup_uris: set[Any] | None = None,
) -> str:
    """Render a body paragraph or bullet into `doc`, moving ALL inline URIs & citations into Word footnotes.
    Returns clean Markdown preview string with superscript footnote indices.
    """
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(left_indent_pt)
    if hanging_pt:
        pf.first_line_indent = Pt(-hanging_pt)
    pf.space_before = Pt(0)
    pf.space_after = Pt(5)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.38

    if prefix:
        r_pre = p.add_run(prefix)
        _style_run(r_pre, size_pt=10.5, bold=False, color=INK)

    md_parts: list[str] = [prefix] if prefix else []
    emitted_keys: set[tuple[str, str]] = set()
    emitted_uris: set[str] = set()
    prev_was_fn = False

    def _norm_note(note: str | None) -> str:
        s = " ".join(_strip_internal_ids((note or "").strip()).split())
        return "" if (not s or _REDUNDANT_WEB_NOTE_RE.match(s)) else s

    def _emit_fn(cite: CitationRef) -> int:
        nonlocal prev_was_fn
        fn_txt, meta = _format_footnote_text(cite, authority_resolver, first_seen_uris=first_seen_uris)
        fn_id = fn_mgr.add_reference(
            p,
            fn_txt,
            url=meta.get("source_url"),
            add_separator=prev_was_fn,
        )
        if first_seen_uris is not None and meta.get("resolved") and cite.uri and cite.uri not in first_seen_uris:
            first_seen_uris[cite.uri] = (
                fn_id,
                str(meta.get("title") or cite.uri)[:48],
            )
        prev_was_fn = True
        footnotes_log.append({"index": fn_id, **meta})
        return fn_id

    # 1. Extract any inline [scheme:...] or bare known URIs directly into footnotes at their exact position
    text = sanitize_xml_text(mp.text or "")
    last_pos = 0
    for m in _COMBINED_INLINE_URI_RE.finditer(text):
        seg = text[last_pos : m.start()]
        if seg:
            r = p.add_run(seg)
            _style_run(r, size_pt=10.5, color=INK)
            md_parts.append(seg)
            prev_was_fn = False
        uri_tok = (m.group(1) or m.group(2) or "").rstrip(".,、。の")
        if uri_tok:
            emitted_uris.add(uri_tok)
            emitted_keys.add((uri_tok, ""))
            if dedup_uris is not None:
                dedup_uris.add(uri_tok)
                dedup_uris.add((uri_tok, ""))
            fn_id = _emit_fn(CitationRef(uri=uri_tok))
            md_parts.append(f"[^{fn_id}]")
        last_pos = m.end()
    tail = text[last_pos:]
    if tail:
        r = p.add_run(tail)
        _style_run(r, size_pt=10.5, color=INK)
        md_parts.append(tail)
        prev_was_fn = False

    # 2. Append explicit structured citations as page-bottom footnotes at paragraph end (strictly 1 source per footnote)
    expanded_cites: list[CitationRef] = []
    for raw_cite in mp.citations:
        if raw_cite.uri and re.search(r"[,、;；]", raw_cite.uri):
            parts = [u.strip() for u in re.split(r"[,、;；]+", raw_cite.uri) if u.strip()]
            for p_u in parts:
                expanded_cites.append(CitationRef(uri=p_u, label=raw_cite.label, note=raw_cite.note))
        else:
            expanded_cites.append(raw_cite)

    for cite in expanded_cites:
        if cite.uri:
            n_note = _norm_note(cite.note)
            key = (cite.uri, n_note)
            if key in emitted_keys or (not n_note and cite.uri in emitted_uris):
                continue
            if dedup_uris is not None and (key in dedup_uris or (not n_note and cite.uri in dedup_uris)):
                continue
            emitted_uris.add(cite.uri)
            emitted_keys.add(key)
            if dedup_uris is not None:
                dedup_uris.add(cite.uri)
                dedup_uris.add(key)
        fn_id = _emit_fn(cite)
        md_parts.append(f"[^{fn_id}]")

    return "".join(md_parts)


def render_docx(
    doc_json: dict[str, Any],
    template_docx: pathlib.Path,
    output_docx: pathlib.Path,
    authority_resolver: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic Legal Memorandum renderer: validated JSON -> formatted .docx with real Word footnotes."""
    memo = LegalMemoDocument.model_validate(doc_json)
    if not memo.date:
        now_jst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
        memo.date = f"{now_jst.year}年{now_jst.month}月{now_jst.day}日"

    if not template_docx.exists():
        build_base_template_docx(template_docx)

    doc = Document(str(template_docx))
    # Clear any initial empty placeholder paragraph in template.docx
    while len(doc.paragraphs) > 0 and not doc.paragraphs[0].text.strip():
        el = doc.paragraphs[0]._element
        el.getparent().remove(el)

    fn_mgr = FootnoteManager(font_name=FONT_NAME)
    footnotes_log: list[dict[str, Any]] = []
    first_seen_uris: dict[str, tuple[int, str]] = {}
    md_lines: list[str] = []

    # ---- Header Block (Title + To / From / Date; NO 御中/拝啓/敬具) ----
    p_kicker = doc.add_paragraph()
    p_kicker.paragraph_format.space_before = Pt(0)
    p_kicker.paragraph_format.space_after = Pt(2)
    r_k = p_kicker.add_run("LEGAL MEMORANDUM")
    _style_run(r_k, size_pt=9.5, bold=True, color=NAVY)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(10)
    r_t = p_title.add_run(sanitize_xml_text(memo.title))
    _style_run(r_t, size_pt=15.0, bold=True, color=NAVY)

    meta_tbl = doc.add_table(rows=3, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_tbl.autofit = False
    _set_table_borders(meta_tbl, outer_color="1B365D", inner_color="D8DEE4", horizontal_only=True)
    meta_rows = [
        ("To", memo.to),
        ("From", memo.from_),
        ("Date", memo.date),
    ]
    for r_idx, (k_label, v_text) in enumerate(meta_rows):
        row = meta_tbl.rows[r_idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Mm(26)
        c1.width = Mm(134)
        _set_cell_margins(c0, top=65, bottom=65, left=80, right=80)
        _set_cell_margins(c1, top=65, bottom=65, left=80, right=80)
        _set_cell_shading(c0, "F6F8FA")
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        _style_run(p0.add_run(k_label), size_pt=10.0, bold=True, color=NAVY)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        _style_run(
            p1.add_run(sanitize_xml_text(v_text or "")),
            size_pt=10.0,
            bold=False,
            color=INK,
        )

    sp_after_meta = doc.add_paragraph()
    sp_after_meta.paragraph_format.space_before = Pt(0)
    sp_after_meta.paragraph_format.space_after = Pt(6)

    md_lines.extend(
        [
            f"# {memo.title}",
            "",
            f"- **To**: {memo.to}",
            f"- **From**: {memo.from_}",
            f"- **Date**: {memo.date}",
            "",
            "---",
            "",
        ]
    )

    # ---- Recursive 4-Level Section Renderer: 1. -> (1) -> (i) -> (a) ----
    # Layout table: (font_size_pt, heading_left_pt, hanging_pt, body_left_pt, space_before_pt, color, bottom_border)
    level_styles = [
        (12.0, 0.0, 18.0, 8.0, 14.0, NAVY, True),
        (11.0, 8.0, 22.0, 18.0, 10.0, INK, False),
        (10.5, 20.0, 22.0, 30.0, 7.0, INK, False),
        (10.5, 32.0, 22.0, 42.0, 5.0, INK, False),
    ]

    def _render_section_body(sec: MemoSection, b_left: float) -> None:
        # Deduplicate repeated citations of the same URI within the same section/bullet group
        sec_dedup_uris: set[str] = set()
        for mp in sec.paragraphs:
            md_p = _render_paragraph_with_footnotes(
                doc,
                fn_mgr,
                footnotes_log,
                mp,
                left_indent_pt=b_left,
                authority_resolver=authority_resolver,
                first_seen_uris=first_seen_uris,
                dedup_uris=sec_dedup_uris,
            )
            md_lines.append(md_p)
            md_lines.append("")

        for bp in sec.bullets:
            md_b = _render_paragraph_with_footnotes(
                doc,
                fn_mgr,
                footnotes_log,
                bp,
                left_indent_pt=b_left + 14.0,
                hanging_pt=12.0,
                prefix="・",
                authority_resolver=authority_resolver,
                first_seen_uris=first_seen_uris,
                dedup_uris=sec_dedup_uris,
            )
            md_lines.append(f"- {md_b.lstrip('・')}")
        if sec.bullets:
            md_lines.append("")

        if sec.table and (sec.table.headers or sec.table.rows):
            if sec.table.caption:
                p_cap = doc.add_paragraph()
                p_cap.paragraph_format.left_indent = Pt(b_left)
                p_cap.paragraph_format.space_before = Pt(4)
                p_cap.paragraph_format.space_after = Pt(2)
                p_cap.paragraph_format.keep_with_next = True
                cap_clean = _render_inline_text_with_footnotes(
                    p_cap,
                    sec.table.caption,
                    fn_mgr,
                    footnotes_log,
                    authority_resolver,
                    first_seen_uris=first_seen_uris,
                    size_pt=9.5,
                    bold=True,
                    color=NAVY,
                )
                md_lines.append(f"**{cap_clean}**")

            ncols = max(
                len(sec.table.headers),
                max((len(r) for r in sec.table.rows), default=0),
            )
            if ncols > 0:
                total_rows = (1 if sec.table.headers else 0) + len(sec.table.rows)
                tbl = doc.add_table(rows=total_rows, cols=ncols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                _set_table_borders(
                    tbl,
                    outer_color="1B365D",
                    inner_color="D0D7DE",
                    horizontal_only=False,
                )
                r_ptr = 0
                if sec.table.headers:
                    _set_table_row_props(tbl.rows[0], is_header=True)
                    h_md_vals: list[str] = []
                    for c_i in range(ncols):
                        cell = tbl.rows[0].cells[c_i]
                        _set_cell_margins(cell, top=70, bottom=70, left=90, right=90)
                        _set_cell_shading(cell, "1B365D")
                        pc = cell.paragraphs[0]
                        pc.paragraph_format.space_before = Pt(0)
                        pc.paragraph_format.space_after = Pt(0)
                        h_raw = str(sec.table.headers[c_i]) if c_i < len(sec.table.headers) else ""
                        h_clean = _render_inline_text_with_footnotes(
                            pc,
                            h_raw,
                            fn_mgr,
                            footnotes_log,
                            authority_resolver,
                            first_seen_uris=first_seen_uris,
                            size_pt=9.5,
                            bold=True,
                            color=WHITE,
                        )
                        h_md_vals.append(h_clean)
                    md_lines.append("| " + " | ".join(h_md_vals) + " |")
                    md_lines.append("| " + " | ".join(["---"] * ncols) + " |")
                    r_ptr = 1
                for row_i, r_vals in enumerate(sec.table.rows):
                    _set_table_row_props(tbl.rows[r_ptr + row_i], is_header=False)
                    row_md_vals: list[str] = []
                    for c_i in range(ncols):
                        cell = tbl.rows[r_ptr + row_i].cells[c_i]
                        _set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
                        if row_i % 2 == 1:
                            _set_cell_shading(cell, "F6F8FA")
                        pc = cell.paragraphs[0]
                        pc.paragraph_format.space_before = Pt(0)
                        pc.paragraph_format.space_after = Pt(0)
                        pc.paragraph_format.line_spacing = 1.25
                        val_raw = str(r_vals[c_i]) if c_i < len(r_vals) else ""
                        val_clean = _render_inline_text_with_footnotes(
                            pc,
                            val_raw,
                            fn_mgr,
                            footnotes_log,
                            authority_resolver,
                            first_seen_uris=first_seen_uris,
                            size_pt=9.5,
                            color=INK,
                        )
                        row_md_vals.append(val_clean)
                    md_lines.append("| " + " | ".join(row_md_vals) + " |")
                p_sp = doc.add_paragraph()
                p_sp.paragraph_format.space_before = Pt(0)
                p_sp.paragraph_format.space_after = Pt(4)
                md_lines.append("")

    def _render_child_subsections(subsections: list[MemoSection], depth: int, parent_b_left: float) -> None:
        # M7: 再帰的に単独子セクション（A→B→C 等）を親へ畳み込み、孤立 (1)/(i)/(a) を全階層で根絶する
        if not subsections:
            return
        if len(subsections) == 1:
            lone = subsections[0]
            lone_head = _strip_duplicate_prefix(lone.heading)
            if lone_head:
                p_lh = doc.add_paragraph()
                p_lh.paragraph_format.left_indent = Pt(parent_b_left)
                p_lh.paragraph_format.space_before = Pt(6)
                p_lh.paragraph_format.space_after = Pt(2)
                p_lh.paragraph_format.keep_with_next = True
                lh_clean = _render_inline_text_with_footnotes(
                    p_lh,
                    lone_head,
                    fn_mgr,
                    footnotes_log,
                    authority_resolver,
                    first_seen_uris=first_seen_uris,
                    size_pt=10.5,
                    bold=True,
                    color=INK,
                )
                md_lines.append(f"**{lh_clean}**")
                md_lines.append("")
            _render_section_body(lone, parent_b_left)
            if lone.subsections:
                _render_child_subsections(lone.subsections, depth, parent_b_left)
        else:
            _render_sections(subsections, depth=depth)

    def _render_sections(sections: list[MemoSection], depth: int = 0) -> None:
        st_idx = min(depth, len(level_styles) - 1)
        f_sz, h_left, h_hang, b_left, sp_before, h_color, has_border = level_styles[st_idx]

        for idx, sec in enumerate(sections, 1):
            marker = _level_marker(depth, idx)
            clean_head = _strip_duplicate_prefix(sec.heading)

            p_h = doc.add_paragraph()
            pf = p_h.paragraph_format
            pf.left_indent = Pt(h_left + h_hang)
            pf.first_line_indent = Pt(-h_hang)
            pf.space_before = Pt(sp_before)
            pf.space_after = Pt(4 if depth == 0 else 3)
            pf.keep_with_next = True
            _style_run(p_h.add_run(f"{marker} "), size_pt=f_sz, bold=True, color=h_color)
            head_clean = _render_inline_text_with_footnotes(
                p_h,
                clean_head,
                fn_mgr,
                footnotes_log,
                authority_resolver,
                first_seen_uris=first_seen_uris,
                size_pt=f_sz,
                bold=True,
                color=h_color,
            )
            full_heading = f"{marker} {head_clean}".strip()
            if has_border:
                _set_paragraph_bottom_border(p_h, color_hex="C5D1DF", size_eighths=6)

            md_hashes = "#" * min(depth + 2, 5)
            md_lines.append(f"{md_hashes} {full_heading}")
            md_lines.append("")

            _render_section_body(sec, b_left)

            if sec.subsections:
                _render_child_subsections(sec.subsections, depth + 1, b_left)

    _render_sections(memo.sections, depth=0)

    # ---- Optional Missing / Open Confirmation Box ----
    if memo.missing_fields:
        p_mf_h = doc.add_paragraph()
        p_mf_h.paragraph_format.space_before = Pt(12)
        p_mf_h.paragraph_format.space_after = Pt(4)
        p_mf_h.paragraph_format.keep_with_next = True
        _style_run(
            p_mf_h.add_run("【未確認事項・要確認前提】"),
            size_pt=10.5,
            bold=True,
            color=NAVY,
        )
        md_lines.append("### 未確認事項・要確認前提")
        md_lines.append("")
        for item in memo.missing_fields:
            p_m = doc.add_paragraph()
            p_m.paragraph_format.left_indent = Pt(18)
            p_m.paragraph_format.first_line_indent = Pt(-12)
            p_m.paragraph_format.space_after = Pt(3)
            _style_run(p_m.add_run("・"), size_pt=9.5, color=MUTED)
            item_clean = _render_inline_text_with_footnotes(
                p_m,
                item,
                fn_mgr,
                footnotes_log,
                authority_resolver,
                first_seen_uris=first_seen_uris,
                size_pt=9.5,
                color=MUTED,
            )
            md_lines.append(f"- {item_clean}")
        md_lines.append("")

    if footnotes_log:
        md_lines.append("---")
        md_lines.append("### 脚注（引用文献・条文引用）")
        md_lines.append("")
        for fn in footnotes_log:
            url_md = f" [{fn['source_url']}]({fn['source_url']})" if fn.get("source_url") else ""
            md_lines.append(f"{fn['index']}. {fn['citation_text']}{url_md}")

    fn_mgr.save_with_footnotes(doc, output_docx)
    return {
        "title": memo.title,
        "output_path": str(output_docx),
        "footnotes": footnotes_log,
        "missing_fields": list(memo.missing_fields),
        "preview_markdown": "\n".join(md_lines).strip(),
    }


def validate_json(doc_json: dict[str, Any]) -> dict[str, Any]:
    """Template-specific structured JSON validation hook for TemplateRegistry."""
    return LegalMemoDocument.model_validate(doc_json).model_dump(by_alias=True)
