"""Standards-compliant OOXML Word Footnotes manager for python-docx.

Generates real Word page-bottom footnotes (word/footnotes.xml + w:footnoteReference)
with proper styles (FootnoteReference superscript + FootnoteText 8.5pt ＭＳ Ｐ明朝),
relationships, and [Content_Types].xml entries so Microsoft Word, LibreOffice, and
Google Docs render native page-bottom citations cleanly with zero corruption warnings.
"""

from __future__ import annotations

import pathlib
import re
import zipfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from docx.document import Document as DocxDocument
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from lxml import etree

_XML_INVALID_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]"
)


def sanitize_xml_text(text: str) -> str:
    """Strip XML 1.0 illegal control chars, surrogates, and U+FFFE/FFFF so lxml never crashes."""
    return _XML_INVALID_RE.sub("", text or "")


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML_NS = "http://www.w3.org/XML/1998/namespace"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
FOOTNOTES_REL_TYPE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes"
)
HYPERLINK_REL_TYPE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
)
FOOTNOTES_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"
)


def _safe_http_url(url: str | None) -> str | None:
    cleaned = sanitize_xml_text(url or "").strip()
    if cleaned.lower().startswith(("http://", "https://")):
        return cleaned
    return None


def _set_run_font(
    rpr: Any, font_name: str, size_half_pts: int, *, superscript: bool = False
) -> None:
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:cs"), font_name)
    rpr.append(rfonts)

    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(size_half_pts))
    rpr.append(sz)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(size_half_pts))
    rpr.append(szcs)

    if superscript:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), "superscript")
        rpr.append(va)


def ensure_footnote_styles(doc: DocxDocument, font_name: str = "ＭＳ Ｐ明朝") -> None:
    """Ensure FootnoteReference and FootnoteText styles exist in word/styles.xml."""
    safe_font = xml_escape(sanitize_xml_text(font_name), {'"': "&quot;"})
    styles_el = doc.styles.element
    existing = {
        s.get(qn("w:styleId"))
        for s in styles_el.findall(qn("w:style"))
        if s.get(qn("w:styleId"))
    }
    if "FootnoteReference" not in existing:
        ref_style = parse_xml(
            f'<w:style {nsdecls("w")} w:type="character" w:styleId="FootnoteReference">'
            f'  <w:name w:val="footnote reference"/>'
            f"  <w:rPr>"
            f'    <w:rFonts w:ascii="{safe_font}" w:hAnsi="{safe_font}" w:eastAsia="{safe_font}" w:cs="{safe_font}"/>'
            f'    <w:vertAlign w:val="superscript"/>'
            f'    <w:sz w:val="18"/>'
            f'    <w:szCs w:val="18"/>'
            f'    <w:color w:val="1B365D"/>'
            f"  </w:rPr>"
            f"</w:style>"
        )
        styles_el.append(ref_style)
    if "FootnoteText" not in existing:
        txt_style = parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="FootnoteText">'
            f'  <w:name w:val="footnote text"/>'
            f"  <w:pPr>"
            f'    <w:spacing w:before="0" w:after="40" w:line="260" w:lineRule="auto"/>'
            f'    <w:ind w:left="280" w:hanging="280"/>'
            f"  </w:pPr>"
            f"  <w:rPr>"
            f'    <w:rFonts w:ascii="{safe_font}" w:hAnsi="{safe_font}" w:eastAsia="{safe_font}" w:cs="{safe_font}"/>'
            f'    <w:sz w:val="17"/>'
            f'    <w:szCs w:val="17"/>'
            f'    <w:color w:val="333333"/>'
            f"  </w:rPr>"
            f"</w:style>"
        )
        styles_el.append(txt_style)
    if "Hyperlink" not in existing:
        hl_style = parse_xml(
            f'<w:style {nsdecls("w")} w:type="character" w:styleId="Hyperlink">'
            f'  <w:name w:val="Hyperlink"/>'
            f"  <w:rPr>"
            f'    <w:rFonts w:ascii="{safe_font}" w:hAnsi="{safe_font}" w:eastAsia="{safe_font}" w:cs="{safe_font}"/>'
            f'    <w:color w:val="1B4F9C"/>'
            f'    <w:u w:val="single"/>'
            f"  </w:rPr>"
            f"</w:style>"
        )
        styles_el.append(hl_style)


class FootnoteManager:
    """Collects page-bottom footnotes (with optional clickable OOXML hyperlinks) and injects valid parts on save."""

    def __init__(self, font_name: str = "ＭＳ Ｐ明朝") -> None:
        self.font_name = font_name
        self._footnotes: list[tuple[int, str, str | None, str | None]] = []

    @property
    def count(self) -> int:
        return len(self._footnotes)

    def add_reference(
        self,
        paragraph: Any,
        footnote_text: str,
        *,
        url: str | None = None,
        url_label: str | None = None,
        add_separator: bool = False,
    ) -> int:
        """Append a superscript Word footnote reference to `paragraph` and register its page-bottom text/hyperlink."""
        fn_id = len(self._footnotes) + 1
        safe_url = _safe_http_url(url)
        safe_lbl = sanitize_xml_text(url_label or "").strip() or safe_url
        self._footnotes.append(
            (fn_id, sanitize_xml_text(footnote_text).strip(), safe_url, safe_lbl)
        )

        if add_separator:
            sep_run = OxmlElement("w:r")
            sep_rpr = OxmlElement("w:rPr")
            sep_rstyle = OxmlElement("w:rStyle")
            sep_rstyle.set(qn("w:val"), "FootnoteReference")
            sep_rpr.append(sep_rstyle)
            _set_run_font(sep_rpr, self.font_name, 16, superscript=True)
            sep_col = OxmlElement("w:color")
            sep_col.set(qn("w:val"), "1B365D")
            sep_rpr.append(sep_col)
            sep_run.append(sep_rpr)
            sep_t = OxmlElement("w:t")
            sep_t.text = ","
            sep_run.append(sep_t)
            paragraph._p.append(sep_run)

        run_el = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        rstyle = OxmlElement("w:rStyle")
        rstyle.set(qn("w:val"), "FootnoteReference")
        rpr.append(rstyle)
        _set_run_font(rpr, self.font_name, 18, superscript=True)
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "1B365D")
        rpr.append(color)
        run_el.append(rpr)

        ref = OxmlElement("w:footnoteReference")
        ref.set(qn("w:id"), str(fn_id))
        run_el.append(ref)
        paragraph._p.append(run_el)
        return fn_id

    def _build_footnotes_parts(self) -> tuple[bytes, bytes | None]:
        root = etree.Element(f"{{{W_NS}}}footnotes", nsmap={"w": W_NS, "r": R_NS})
        rel_root = etree.Element(f"{{{REL_NS}}}Relationships", nsmap={None: REL_NS})
        url_to_rid: dict[str, str] = {}

        # Required OOXML separator (-1) and continuationSeparator (0)
        for sep_id, sep_type, sep_tag in (
            ("-1", "separator", "separator"),
            ("0", "continuationSeparator", "continuationSeparator"),
        ):
            fn = etree.SubElement(root, f"{{{W_NS}}}footnote")
            fn.set(f"{{{W_NS}}}type", sep_type)
            fn.set(f"{{{W_NS}}}id", sep_id)
            p = etree.SubElement(fn, f"{{{W_NS}}}p")
            ppr = etree.SubElement(p, f"{{{W_NS}}}pPr")
            sp = etree.SubElement(ppr, f"{{{W_NS}}}spacing")
            sp.set(f"{{{W_NS}}}after", "0")
            sp.set(f"{{{W_NS}}}line", "240")
            sp.set(f"{{{W_NS}}}lineRule", "auto")
            r = etree.SubElement(p, f"{{{W_NS}}}r")
            etree.SubElement(r, f"{{{W_NS}}}{sep_tag}")

        # Actual numbered footnotes (1..N)
        for fn_id, text, safe_url, safe_lbl in self._footnotes:
            fn = etree.SubElement(root, f"{{{W_NS}}}footnote")
            fn.set(f"{{{W_NS}}}id", str(fn_id))
            p = etree.SubElement(fn, f"{{{W_NS}}}p")
            ppr = etree.SubElement(p, f"{{{W_NS}}}pPr")
            pstyle = etree.SubElement(ppr, f"{{{W_NS}}}pStyle")
            pstyle.set(f"{{{W_NS}}}val", "FootnoteText")
            sp = etree.SubElement(ppr, f"{{{W_NS}}}spacing")
            sp.set(f"{{{W_NS}}}before", "0")
            sp.set(f"{{{W_NS}}}after", "40")
            sp.set(f"{{{W_NS}}}line", "260")
            sp.set(f"{{{W_NS}}}lineRule", "auto")
            ind = etree.SubElement(ppr, f"{{{W_NS}}}ind")
            ind.set(f"{{{W_NS}}}left", "280")
            ind.set(f"{{{W_NS}}}hanging", "280")

            # Footnote numeral mark
            r_ref = etree.SubElement(p, f"{{{W_NS}}}r")
            rpr_ref = etree.SubElement(r_ref, f"{{{W_NS}}}rPr")
            rstyle = etree.SubElement(rpr_ref, f"{{{W_NS}}}rStyle")
            rstyle.set(f"{{{W_NS}}}val", "FootnoteReference")
            _set_run_font(rpr_ref, self.font_name, 16, superscript=True)
            etree.SubElement(r_ref, f"{{{W_NS}}}footnoteRef")

            # Space + citation body text (handle multi-line text with <w:br/>)
            r_body = etree.SubElement(p, f"{{{W_NS}}}r")
            rpr_body = etree.SubElement(r_body, f"{{{W_NS}}}rPr")
            _set_run_font(rpr_body, self.font_name, 17, superscript=False)
            col = etree.SubElement(rpr_body, f"{{{W_NS}}}color")
            col.set(f"{{{W_NS}}}val", "333333")
            lines = (text or "").splitlines() or [""]
            for idx, ln in enumerate(lines):
                if idx > 0:
                    etree.SubElement(r_body, f"{{{W_NS}}}br")
                t_el = etree.SubElement(r_body, f"{{{W_NS}}}t")
                t_el.set(f"{{{XML_NS}}}space", "preserve")
                t_el.text = f" {ln}" if idx == 0 else ln

            # Clickable OOXML hyperlink for source URL
            if safe_url:
                rid = url_to_rid.get(safe_url)
                if rid is None:
                    rid = f"rId{len(url_to_rid) + 1}"
                    url_to_rid[safe_url] = rid
                    rel = etree.SubElement(rel_root, f"{{{REL_NS}}}Relationship")
                    rel.set("Id", rid)
                    rel.set("Type", HYPERLINK_REL_TYPE)
                    rel.set("Target", safe_url)
                    rel.set("TargetMode", "External")

                r_sp = etree.SubElement(p, f"{{{W_NS}}}r")
                rpr_sp = etree.SubElement(r_sp, f"{{{W_NS}}}rPr")
                _set_run_font(rpr_sp, self.font_name, 17, superscript=False)
                t_sp = etree.SubElement(r_sp, f"{{{W_NS}}}t")
                t_sp.set(f"{{{XML_NS}}}space", "preserve")
                t_sp.text = " "

                hl = etree.SubElement(p, f"{{{W_NS}}}hyperlink")
                hl.set(f"{{{R_NS}}}id", rid)
                hl.set(f"{{{W_NS}}}history", "1")
                r_hl = etree.SubElement(hl, f"{{{W_NS}}}r")
                rpr_hl = etree.SubElement(r_hl, f"{{{W_NS}}}rPr")
                hl_rstyle = etree.SubElement(rpr_hl, f"{{{W_NS}}}rStyle")
                hl_rstyle.set(f"{{{W_NS}}}val", "Hyperlink")
                _set_run_font(rpr_hl, self.font_name, 16, superscript=False)
                hl_col = etree.SubElement(rpr_hl, f"{{{W_NS}}}color")
                hl_col.set(f"{{{W_NS}}}val", "1B4F9C")
                hl_u = etree.SubElement(rpr_hl, f"{{{W_NS}}}u")
                hl_u.set(f"{{{W_NS}}}val", "single")
                t_hl = etree.SubElement(r_hl, f"{{{W_NS}}}t")
                t_hl.text = safe_lbl or safe_url

        fn_bytes = etree.tostring(
            root, xml_declaration=True, encoding="UTF-8", standalone=True
        )
        rels_bytes = (
            etree.tostring(
                rel_root, xml_declaration=True, encoding="UTF-8", standalone=True
            )
            if url_to_rid
            else None
        )
        return fn_bytes, rels_bytes

    def save_with_footnotes(self, doc: DocxDocument, output_path: pathlib.Path) -> None:
        """Atomically save `doc` to `output_path` with valid word/footnotes.xml + hyperlink rels + content types.
        Builds footnotes XML BEFORE touching disk and cleans up temp files on failure (zero orphan .docx).
        """
        ensure_footnote_styles(doc, font_name=self.font_name)
        footnotes_bytes, footnotes_rels_bytes = (
            self._build_footnotes_parts() if self._footnotes else (None, None)
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        stage1_path = output_path.with_suffix(".stage1.tmp")
        stage2_path = output_path.with_suffix(".stage2.tmp")
        try:
            doc.save(str(stage1_path))
            if footnotes_bytes is None:
                stage1_path.replace(output_path)
                return

            with (
                zipfile.ZipFile(stage1_path, "r") as zin,
                zipfile.ZipFile(
                    stage2_path, "w", compression=zipfile.ZIP_DEFLATED
                ) as zout,
            ):
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename in (
                        "word/footnotes.xml",
                        "word/_rels/footnotes.xml.rels",
                    ):
                        continue
                    if item.filename == "[Content_Types].xml":
                        ct_root = etree.fromstring(data)
                        has_fn_ct = any(
                            el.get("PartName") == "/word/footnotes.xml"
                            for el in ct_root.findall(f"{{{CT_NS}}}Override")
                        )
                        if not has_fn_ct:
                            ov = etree.SubElement(ct_root, f"{{{CT_NS}}}Override")
                            ov.set("PartName", "/word/footnotes.xml")
                            ov.set("ContentType", FOOTNOTES_CONTENT_TYPE)
                        data = etree.tostring(
                            ct_root,
                            xml_declaration=True,
                            encoding="UTF-8",
                            standalone=True,
                        )
                    elif item.filename == "word/_rels/document.xml.rels":
                        rel_root = etree.fromstring(data)
                        has_fn_rel = any(
                            el.get("Type") == FOOTNOTES_REL_TYPE
                            for el in rel_root.findall(f"{{{REL_NS}}}Relationship")
                        )
                        if not has_fn_rel:
                            used_ids = {
                                el.get("Id") or ""
                                for el in rel_root.findall(f"{{{REL_NS}}}Relationship")
                            }
                            rid_num = 1
                            while f"rId{rid_num}" in used_ids:
                                rid_num += 1
                            rel = etree.SubElement(
                                rel_root, f"{{{REL_NS}}}Relationship"
                            )
                            rel.set("Id", f"rId{rid_num}")
                            rel.set("Type", FOOTNOTES_REL_TYPE)
                            rel.set("Target", "footnotes.xml")
                        data = etree.tostring(
                            rel_root,
                            xml_declaration=True,
                            encoding="UTF-8",
                            standalone=True,
                        )
                    zout.writestr(item, data)

                zout.writestr("word/footnotes.xml", footnotes_bytes)
                if footnotes_rels_bytes is not None:
                    zout.writestr("word/_rels/footnotes.xml.rels", footnotes_rels_bytes)

            stage2_path.replace(output_path)
        finally:
            for tmp_p in (stage1_path, stage2_path):
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass
