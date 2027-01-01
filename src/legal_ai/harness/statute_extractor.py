"""Single-shot structured statute reference extractor (unstructured Japanese prose -> JSON).

Primary semantic extraction layer of Neuro-Symbolic citation verification:
- Local LLM reads Japanese legal prose (headings, tables, abbreviated references like
  '政令7条'/'府令43条'/'同法27条の2', trailing law names) and outputs structured
  `{law_name, article}` JSON using the session's verified law titles as context.
- Verification (e-Gov master lookup + fetched-source matching + pass/fail decision)
  remains 100% deterministic in `citation_gate.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.harness.citation_scanner import (
    _ANY_ARTICLE_RE,
    _format_article_display_and_variants,
    _normalize_for_legal_scan,
    _resolve_law_name_boundary_safe,
    _scan_statute_article_citations,
)
from legal_ai.harness.local_json_client import call_local_llm_json
from legal_ai.mcp_gateway.egov_client import normalize_article_key
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService

_SYSTEM_PROMPT = (
    "あなたは日本語法務文書から「法的根拠として言及されている法令名と条番号」を構造化抽出する専用エクストラクタである。\n"
    "以下のルールに従い、JSONオブジェクト1個のみを出力せよ（前置き・解説・合否判定・Markdown装飾は禁止）：\n"
    '{"mentions": [{"span": "本文中の表記", "law_name": "正式法令名（特定不能ならnull）", "article": "条番号（例: 27-2, 43-2-2, 7）"}]}\n\n'
    "ルール：\n"
    "1. 本文中で法的根拠として言及されたすべての条文（明示法令名、省略表記『27条の2』、略称『政令7条』『府令43条』『同法』『同令』、表内、後置表記等）を文脈から正確に帰属させて漏れなく抽出せよ。\n"
    "2. 『政令7条』『府令125条』『同法27条の2』のような省略・一般呼称は、文脈および参考候補リスト（この調査で参照した正式法令名）から該当する正式法令名（例：`金融商品取引法施行令`）へ解決して出力せよ。候補にも文脈にも該当法令がない架空・不明法令名は本文中の名称をそのまま出力せよ。\n"
    "3. 複数条文の並列（例:『125条・132条』）は1条ずつ別要素に展開し、条番号は算用数字とハイフンで正規化せよ（項番号は含めない）。\n"
    "4. 条文番号のない委任句（『政令で定める場合』等）、契約・規約の条項、件数表現（『3条件』『全5条』）は抽出しないこと。\n"
    "5. 同一の (law_name, article) ペアは重複出力せず1件にまとめよ。"
)


def _chunk_text_for_extraction(text: str, max_chunk_chars: int = 14000, max_chunks: int = 3) -> list[str]:
    """H1: 長文回答（16,000字超）も段落境界で分割して取りこぼしなく抽出する。"""
    if len(text) <= max_chunk_chars:
        return [text]
    chunks: list[str] = []
    pos = 0
    n = len(text)
    while pos < n and len(chunks) < max_chunks:
        end = min(n, pos + max_chunk_chars)
        if end < n:
            nl = text.rfind("\n", pos + max_chunk_chars // 2, end)
            if nl > pos:
                end = nl + 1
        chunks.append(text[pos:end])
        pos = end
    return chunks


def extract_statute_mentions_via_local_llm(
    cfg: RuntimeConfig,
    answer_text: str,
    candidate_law_titles: list[str] | None = None,
    *,
    timeout_sec: float = 25.0,
) -> list[dict[str, Any]] | None:
    """Call local OpenAI-compatible LLM (fast JSON prefill) to extract statute mentions.
    Returns list of `{span, law_name, article}` dicts, or `None` if unavailable/failed.
    """
    cand_block = ""
    if candidate_law_titles:
        uniq = list(dict.fromkeys(t for t in candidate_law_titles if t))[:12]
        cand_block = "参考（この調査で参照した法令正式名称候補）：\n" + "\n".join(f"- {t}" for t in uniq) + "\n\n"

    chunks = _chunk_text_for_extraction(answer_text)
    merged: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    any_succeeded = False

    for chunk in chunks:
        parsed = call_local_llm_json(
            cfg,
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=(
                f"{cand_block}以下の本文から法的根拠として言及されているすべての法令・条文をJSONで抽出せよ：\n\n{chunk}"
            ),
            prefill='{"mentions": [',
            max_tokens=1500,
            timeout_sec=timeout_sec,
            allow_plain_retry_on_400=True,
        )
        if not parsed or not isinstance(parsed.get("mentions"), list):
            continue
        any_succeeded = True
        for item in parsed["mentions"]:
            if not isinstance(item, dict):
                continue
            art = str(item.get("article") or "").strip()
            if not art:
                continue
            law_name = item.get("law_name")
            norm_ln = str(law_name).strip() if law_name else None
            key = (norm_ln or "", art)
            if key not in seen_pairs:
                seen_pairs.add(key)
                merged.append(
                    {
                        "span": str(item.get("span") or "").strip(),
                        "law_name": norm_ln,
                        "article": art,
                    }
                )
    return merged if any_succeeded else None


def verify_statute_mentions(
    service: PublicLegalService,
    text: str,
    *,
    verified_law_articles: set[tuple[str, str]],
    verified_text_blob: str,
    network_law_pairs: set[tuple[str, str]] | None = None,
    primary_auths: list[dict[str, Any]] | None = None,
    cfg: RuntimeConfig | None = None,
    statute_extractor_fn: Callable[[str, list[str]], list[dict[str, Any]] | None] | None = None,
    direct_only_regex: bool = False,
    context_label: str = "",
) -> list[str]:
    """Single shared Neuro-Symbolic statute citation verifier for both Research and Writing.

    1. Neural semantic layer: Local LLM (`extract_statute_mentions_via_local_llm`) reads
       Japanese prose with the session's verified official law titles as context and outputs
       structured `{law_name, article}` pairs.
    2. Symbolic verification layer: Deterministic e-Gov resolution + verified-article lookup +
       H1 anti-skip guard (regex catches any article number the LLM omitted).
    3. Offline fallback: Deterministic scanner when local LLM is offline / not configured.
    """
    errors: list[str] = []
    net_pairs = network_law_pairs or set()
    verified_law_ids = {lid for lid, _ in verified_law_articles}
    norm_text = _normalize_for_legal_scan(text)

    raw_scanned = _scan_statute_article_citations(service, text)
    scanned_items = (
        [it for it in raw_scanned if it.get("attribution") == "direct" or it["status"] == "unresolved_law"]
        if direct_only_regex
        else raw_scanned
    )

    items_to_verify: list[dict[str, Any]] = []
    used_llm_extractor = False

    if _ANY_ARTICLE_RE.search(norm_text) and (statute_extractor_fn is not None or cfg is not None):
        candidate_law_titles: list[str] = []
        # Prefer clean official law titles from e-Gov master first so LLM resolves abbreviations cleanly
        for lid in sorted(verified_law_ids):
            r_law = service.egov.resolve(lid)
            if r_law.get("found") and r_law.get("title"):
                candidate_law_titles.append(str(r_law["title"]))
        for a in primary_auths or []:
            if a.get("source_type") == "law":
                t = str(a.get("law_title") or a.get("title") or "").strip()
                if t:
                    candidate_law_titles.append(t)

        extracted: list[dict[str, Any]] | None = None
        if statute_extractor_fn is not None:
            extracted = statute_extractor_fn(text, candidate_law_titles)
        elif cfg is not None:
            extracted = extract_statute_mentions_via_local_llm(cfg, text, candidate_law_titles)

        if extracted is not None:
            used_llm_extractor = True
            llm_covered_arts: set[str] = set()
            for ex in extracted:
                art_key = normalize_article_key(str(ex.get("article") or ""))
                if not art_key:
                    continue
                art_norm = art_key.replace("_", "-")
                llm_covered_arts.add(art_norm)
                art_disp, _ = _format_article_display_and_variants(art_key.replace("_", "の").replace("-", "の"))
                raw_ln = str(ex.get("law_name") or "").strip()
                raw_span = str(ex.get("span") or "").strip() or f"{raw_ln}{art_disp}"
                if not raw_ln:
                    items_to_verify.append(
                        {
                            "status": "unattributed",
                            "law_id": None,
                            "law_title": "",
                            "art_norm": art_norm,
                            "art_disp": art_disp,
                            "raw_span": raw_span,
                        }
                    )
                    continue
                lres = _resolve_law_name_boundary_safe(service, raw_ln)
                if lres and lres.get("law_id"):
                    items_to_verify.append(
                        {
                            "status": "resolved",
                            "law_id": str(lres["law_id"]),
                            "law_title": str(lres.get("title") or raw_ln),
                            "art_norm": art_norm,
                            "art_disp": art_disp,
                            "raw_span": raw_span,
                        }
                    )
                else:
                    items_to_verify.append(
                        {
                            "status": "unresolved_law",
                            "law_id": None,
                            "law_title": raw_ln,
                            "art_norm": art_norm,
                            "art_disp": art_disp,
                            "raw_span": raw_span,
                        }
                    )
            # H1 anti-skip guard: deterministically catch any article number the LLM omitted
            for si in scanned_items:
                if si["art_norm"] not in llm_covered_arts:
                    items_to_verify.append(si)

    if not used_llm_extractor:
        items_to_verify = list(scanned_items)

    checked: set[tuple[str, str, str]] = set()
    prefix = f"{context_label}に" if context_label else ""
    for item in items_to_verify:
        st_kind = item["status"]
        art_norm = item["art_norm"]
        art_disp = item["art_disp"]
        law_title = item["law_title"]
        lid = item["law_id"]

        if st_kind == "resolved" and lid:
            key = ("resolved", lid, art_norm)
            if key in checked:
                continue
            checked.add(key)
            if (lid, art_norm) in verified_law_articles or (lid, art_norm) in net_pairs:
                continue
            if context_label:
                errors.append(
                    f"条文根拠未確認: {prefix}「{law_title}{art_disp}」の記載がありますが、該当条文の裏付けとなる一次資料が検証されていません。"
                )
            else:
                errors.append(
                    f"条文根拠未確認: 「{law_title}{art_disp}」に言及していますが、"
                    f"該当条文URI (`[law:{lid}#{art_norm}]`) または該当法令・条文を含む一次資料が検証されていません。`pub_law_get_article` で実条文を取得して引用してください。"
                )
        elif st_kind == "unresolved_law":
            key = ("unresolved", law_title, art_norm)
            if key in checked:
                continue
            checked.add(key)
            if item["raw_span"] in verified_text_blob:
                continue
            errors.append(
                f"未確認法令引用: 「{law_title}{art_disp}」は法令名簿および取得済み一次資料のいずれでも確認できません。実在する法令・取得済み一次資料のみ記載してください。"
            )
        else:
            key = ("unattributed", law_title, art_norm)
            if key in checked:
                continue
            checked.add(key)
            if not law_title and len(verified_law_ids) == 1:
                only_lid = next(iter(verified_law_ids))
                if (only_lid, art_norm) in verified_law_articles:
                    continue
            errors.append(
                f"帰属先不明の条文引用: 「{law_title}{art_disp}」は該当法令が特定・検証できません。法令名と取得済み一次資料URIを明記してください。"
            )

    return errors
