"""ADK ResearchPipeline (Step 1 QueryPlanner -> Step 2 non-AI MultiSourceRetriever -> Step 3 Triage -> Step 4 Loop + Gate 1)."""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
import uuid
from collections.abc import AsyncGenerator, Callable
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pydantic import PrivateAttr, ValidationError

from legal_ai.config import RuntimeConfig
from legal_ai.harness.callbacks.guards import (
    get_session_handle_map,
    make_after_tool_guard,
    make_before_model_guard,
    make_before_tool_guard,
    reset_turn_handle_map,
)
from legal_ai.harness.model_factory import build_model
from legal_ai.harness.skill_loader import SkillLoader
from legal_ai.harness.statute_extractor import extract_statute_mentions_via_local_llm
from legal_ai.harness.web_query_screener import screen_web_query_via_local_llm
from legal_ai.mcp_gateway.egov_client import normalize_article_key
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.mcp_gateway.uri import extract_uri_candidates, parse_unified_uri
from legal_ai.schemas.research import (
    AuthorityItem,
    CandidateHit,
    ResearchPacket,
    SearchPlan,
    SearchTraceItem,
    TriageList,
)

# C-1 & R2-1..R2-4 & R3: NFKC正規化＋空白/装飾/法令番号括弧除去後の厳格検査パターン
# R3-#1: (?:法律|法)(?:施行規則|施行令|施行細則)? を貪欲結合し、「銀行法施行規則」が「銀行法」に誤帰属する事故を防止
_LAW_SUFFIX_PAT = (
    r"(?:(?:法律|法)(?:施行規則|施行令|施行細則)?|施行規則|施行令|施行細則|内閣府令|府令|省令|政令|規則|条例|憲法|令)"
)
_ART_NUM_PAT = (
    r"([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)条"
    r"((?:の[0-9〇○一二三四五六七八九十百千]+)*)"
)
_STATUTE_ARTICLE_RE = re.compile(
    rf"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{{1,28}}?{_LAW_SUFFIX_PAT})第?{_ART_NUM_PAT}"
)
# R3-#2 & R4: 「第」なしの条番号も全件捕捉し、「3条件」「5条項」「条約」「1条目(※『目的』は除外しない)」のみ除外
_ANY_ARTICLE_RE = re.compile(rf"(第)?{_ART_NUM_PAT}(?![件項文別種約]|目(?!的))")
_LAW_NAME_CAND_RE = re.compile(rf"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{{1,28}}?{_LAW_SUFFIX_PAT})")
_DIRECT_LAW_END_RE = re.compile(rf"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{{1,28}}?{_LAW_SUFFIX_PAT})$")
_DATE_PART_PAT = (
    r"(?:"
    r"(?:昭和|平成|令和|昭|平|令)(?:元|[0-9〇○一二三四五六七八九十]+)(?:年(?:[0-9〇○一二三四五六七八九十]+月(?:[0-9〇○一二三四五六七八九十]+日)?)?|\.[0-9]{1,2}(?:\.[0-9]{1,2})?)"
    r"|(?:19|20)[0-9]{2}(?:年(?:[0-9]{1,2}月(?:[0-9]{1,2}日)?)?|\.[0-9]{1,2}(?:\.[0-9]{1,2})?)"
    r")"
)
_COURT_PREFIX_PAT = (
    r"(?:最高裁判所|最高裁|最大判|最大決|最判|最決|"
    r"(?:東京|大阪|名古屋|福岡|札幌|仙台|広島|高松|知財)?(?:高裁|地裁|簡裁|高判|地判|簡判|高決|地決|高等裁判所|地方裁判所))"
)
# R3-#3 & R4: 西暦表記・助詞「の/は」・判決/決定・括弧・逆語順「平成15年2月14日の最高裁判決」にも対応
_COURT_CASE_RE = re.compile(
    _COURT_PREFIX_PAT
    + r"(?:大法廷|第[一二三123]小法廷)?(?:の|は|判決|決定|[\(（])*"
    + _DATE_PART_PAT
    + r"|第[一二三123]小法廷(?:の|は|判決|決定|[\(（])*"
    + _DATE_PART_PAT
    + r"|"
    + _DATE_PART_PAT
    + r"(?:の)?"
    + _COURT_PREFIX_PAT
)
_FSA_CLAIM_RE = re.compile(r"金融庁(?:の考え方|パブコメ|監督指針|ガイドライン|Q&A)では")
_DEFINITIVE_CLAIM_RE = re.compile(
    r"(?:違法|適法|刑事罰|罰則|懲役|罰金|義務があり|義務がある|義務はありません|義務を負う|義務を負わない|不要です|不要である|禁止されて|違反します|違反しません|違反する|該当します|該当しません|に該当する|に該当しない|有効です|無効です|問題ありません|問題ない|差し支えありません|営業できます|営業可能|免除され)"
)
_LEGAL_CONCL_CLAUSE_RE = re.compile(
    r"(?:登録|届出|認可|許可|ライセンス|義務|責任|規制|違反|対象|免除|適用|該当|適法|違法|禁止|有効|無効|必要|不要).{0,14}(?:です|ます|ません|ない|できます|できません|ありません|なります|られます|である|となる|を要する|を要しない|を負う|を負わない|に該当する|に該当しない|が適用される|は適用されない|が必要|は不要|不要|可能)"
)
_NO_DATA_CLAUSE_RE = re.compile(
    r"(?:資料|情報|見解|判例|回答|指針|条文|結果|該当|データ).{0,20}(?:見つかりません|見当たりません|ありませんでした|確認できません|確認できていません|未確認|未配置|未接続|0件)"
)
_VERDICT_GUARD_RE = re.compile(
    r"(?:違法|適法|刑事罰|罰則|義務|不要|必要|禁止|違反|有効|無効|免除|営業でき|負う|要する|対象|適用|該当し|に該当)"
)
_CLARIFY_QUESTION_END_RE = re.compile(
    r"(?:[？?]|教えてください|お知らせください|ご教示ください|確認させてください|確認したい(?:です|点)|お聞かせください)[。．.]*$"
)
_WESTERN_DATE_RE = re.compile(
    r"((?:19|20)[0-9]{2})(?:年(?:([0-9]{1,2})月(?:([0-9]{1,2})日)?)?|\.([0-9]{1,2})(?:\.([0-9]{1,2}))?)"
)
_NON_STATUTE_COUNT_PREFIX_RE = re.compile(r"(?:全|計|合計|約|収録条数:?|条数:?|残り|計約)$")
_IGNORED_SCHEMES = frozenset({"http", "https", "mailto", "tel", "ftp", "data"})
_LAW_PRONOUNS = frozenset(
    {
        "同法",
        "本法",
        "当該法",
        "法",
        "同令",
        "本令",
        "令",
        "同府令",
        "本府令",
        "府令",
        "同規則",
        "本規則",
        "規則",
    }
)
_SUBORDINATE_PRONOUN_RE = re.compile(r"(同法|本法|当該法)(施行規則|施行令|施行細則)$")
_NON_STATUTE_DOC_WORDS = (
    "契約",
    "規約",
    "約款",
    "定款",
    "規程",
    "内規",
    "指針",
    "要領",
    "基準",
    "条約",
    "協定",
    "合意書",
    "覚書",
    "ガイドライン",
    "マニュアル",
)
_NON_STATUTE_SUFFIXES = (
    "方法",
    "手法",
    "違法",
    "適法",
    "合法",
    "不法",
    "用法",
    "療法",
    "製法",
    "立法",
    "司法",
    "書法",
    "文法",
    "算法",
    "寸法",
)
_BOUNDARY_PREFIX_END_RE = re.compile(
    r"(?:[、。・「」『』（）\(\)\[\]\|/,:;\sはがをにでとやもへ]|"
    r"したがって|すなわち|よって|なお|また|ただし|しかし|例えば|および|及び|並びに|または|又は|あるいは|"
    r"において|について|における|による|により|に基づき|基づく|本件|当該|改正前|改正後|改正|現行|旧|新)$"
)
_KANJI_ERA_OFFSETS = {
    "明治": 1867,
    "明": 1867,
    "大正": 1911,
    "大": 1911,
    "昭和": 1925,
    "昭": 1925,
    "平成": 1988,
    "平": 1988,
    "令和": 2018,
    "令": 2018,
}
_ERA_DATE_RE = re.compile(
    r"(昭和|平成|令和|明治|大正|昭|平|令)(元|[0-9〇○一二三四五六七八九十]+)(?:年(?:([0-9〇○一二三四五六七八九十]+)月(?:([0-9〇○一二三四五六七八九十]+)日)?)?|\.([0-9]{1,2})(?:\.([0-9]{1,2}))?)"
)


def _jp_num_to_int(s: str | None) -> int | None:
    if not s:
        return None
    if s == "元":
        return 1
    s_n = unicodedata.normalize("NFKC", s)
    if s_n.isdigit():
        return int(s_n)
    digits = {c: i for i, c in enumerate("〇一二三四五六七八九")}
    digits["○"] = 0
    try:
        if not re.search("[十百千]", s_n):
            return int("".join(str(digits[c]) for c in s_n))
        tot = cur = 0
        for c in s_n:
            if c in "十百千":
                tot += (cur or 1) * {"十": 10, "百": 100, "千": 1000}[c]
                cur = 0
            else:
                cur = digits[c]
        return tot + cur
    except (KeyError, ValueError):
        return None


def _parse_case_mention(
    case_ref: str,
) -> tuple[str | None, int | None, int | None, int | None]:
    """判例言及文字列から (裁判所レベル, 西暦年, 月, 日) を抽出する (R2-4)。"""
    court_level: str | None = None
    if re.search(r"最高裁|最大判|最大決|最判|最決|小法廷", case_ref):
        court_level = "最高裁"
    elif re.search(r"高裁|高判|高決|高等裁判所", case_ref):
        court_level = "高裁"
    elif re.search(r"地裁|地判|地決|地方裁判所", case_ref):
        court_level = "地裁"
    elif re.search(r"簡裁|簡判", case_ref):
        court_level = "簡裁"
    m = _ERA_DATE_RE.search(case_ref)
    if m:
        base = _KANJI_ERA_OFFSETS.get(m.group(1))
        yr_n = _jp_num_to_int(m.group(2))
        year = (base + yr_n) if (base and yr_n) else None
        month = _jp_num_to_int(m.group(3) or m.group(5))
        day = _jp_num_to_int(m.group(4) or m.group(6))
        return court_level, year, month, day
    mw = _WESTERN_DATE_RE.search(case_ref)
    if mw:
        year = int(mw.group(1))
        month = _jp_num_to_int(mw.group(2) or mw.group(4))
        day = _jp_num_to_int(mw.group(3) or mw.group(5))
        return court_level, year, month, day
    return court_level, None, None, None


def _is_case_verified(case_ref: str, verified_auths: list[dict[str, Any]], verified_text_blob: str) -> bool:
    """R2-4: 判例言及を検証済み判例メタデータ（裁判所・言渡日）または一次資料原文と1件ずつ厳格照合する。"""
    if case_ref in verified_text_blob:
        return True
    court_level, year, month, day = _parse_case_mention(case_ref)
    if year is None:
        return False
    # 存在しない月日（例: 2月31日）は即不合格
    if month is not None and not (1 <= month <= 12):
        return False
    if day is not None and not (1 <= day <= 31):
        return False
    if month is not None and day is not None:
        import datetime as _dt

        try:
            _dt.date(year, month, day)
        except ValueError:
            return False

    for a in verified_auths:
        if a.get("source_type") != "hanrei":
            continue
        as_of = str(a.get("as_of") or "")
        if not as_of:
            continue
        # 裁判所レベルの整合確認
        title_and_court = str(a.get("title") or "") + " " + str(a.get("court_name") or "")
        if court_level == "最高裁" and not re.search(r"最高裁|最判|最大判|最決|最大決", title_and_court):
            continue
        if court_level == "高裁" and not re.search(r"高裁|高判|高決|高等裁判所", title_and_court):
            continue
        if court_level == "地裁" and not re.search(r"地裁|地判|地決|地方裁判所", title_and_court):
            continue
        if month is not None and day is not None:
            if as_of == f"{year:04d}-{month:02d}-{day:02d}":
                return True
        elif month is not None:
            if as_of.startswith(f"{year:04d}-{month:02d}-"):
                return True
        elif as_of.startswith(f"{year:04d}-"):
            return True
    return False


def _normalize_for_legal_scan(text: str) -> str:
    """NFKC正規化・Markdown装飾除去・法令番号括弧のみ除去（一般括弧内の法令言及は保持）・空白除去。"""
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[*_`]+", "", s)
    # C-1: 法令番号の括弧書き（例: (昭和56年法律第59号)）だけ除去し、（銀行法第999条）等は絶対に削らない
    s = re.sub(
        r"\((?:明治|大正|昭和|平成|令和)[^()]{1,36}号\)",
        "",
        s,
    )
    s = re.sub(r"[ \t\u3000]+", "", s)
    return s


def _has_legal_conclusion(text: str) -> bool:
    """R3-#4/R3-#5 & R4-B: 節単位（常体・読点なし「が」含む）で法的断定を検出しつつ、
    純粋な「該当する一次資料は見つかりませんでした」節は誤遮断しない。
    """
    clauses = [
        c.strip()
        for c in re.split(
            r"[。\n]+|(?:が、|が(?=(?:念のため|業態|御社|前提|確認|具体|教え|お聞|まず|以下))|けれど|けど|ので|ため、|から、|、なお|、また)",
            text,
        )
        if c.strip()
    ]
    for clause in clauses:
        if _NO_DATA_CLAUSE_RE.search(clause) and not _VERDICT_GUARD_RE.search(clause):
            continue
        if _DEFINITIVE_CLAIM_RE.search(clause):
            return True
        if _CLARIFY_QUESTION_END_RE.search(clause):
            if re.search(
                r"(?:必要ありません|必要はありません|不要です|不要である|義務はありません|問題ありません|該当します|該当しません|違反します|適用されます)",
                clause,
            ):
                return True
            continue
        if _LEGAL_CONCL_CLAUSE_RE.search(clause):
            return True
    return False


def _is_pure_clarification(text: str) -> bool:
    """R2-6 & R3-#5: ツール未使用の聞き返し応答に法的断定・結論が混入していないか節構造で検査する。"""
    if not (("？" in text) or ("?" in text) or ("教えてください" in text)):
        return False
    return not _has_legal_conclusion(text)


def _is_uri_seen(uri: str, seen_set: set[str], supported_schemes: set[str]) -> bool:
    """C-3 & R2-9: 回答で引用されたURIが本ターンのツール実行で実際に取得された版・段落か厳格判定する。"""
    if uri in seen_set:
        return True
    p = parse_unified_uri(uri, allowed_schemes=supported_schemes)
    scheme = p.get("scheme")
    if scheme == "law" and p.get("law_id"):
        lid = p["law_id"]
        art = str(p.get("article") or "").replace("_", "-")
        as_of = p.get("as_of")
        for su in seen_set:
            if not su.startswith(f"law:{lid}"):
                continue
            sp = parse_unified_uri(su, allowed_schemes=supported_schemes)
            if sp.get("law_id") == lid and sp.get("as_of") == as_of:
                s_art = str(sp.get("article") or "").replace("_", "-")
                if s_art == art or (not art and s_art):
                    return True
    elif scheme == "hanrei" and p.get("hanrei_id"):
        hid = p["hanrei_id"]
        # R2-9: 段落指定(#200等)は完全一致のみ許可。文書URI(hanrei:H...)のみ同事件の任意取得段落から許可
        if p.get("para_seq") is None:
            if f"hanrei:{hid}" in seen_set:
                return True
            prefix = f"hanrei:{hid}#"
            if any(su.startswith(prefix) for su in seen_set):
                return True
    return False


def _resolve_law_name_boundary_safe(service: PublicLegalService, raw_prefix: str) -> dict[str, Any] | None:
    """R2-3: 境界（助詞・接続語・記号）で区切れる場合のみ先頭を削って法令名を解決する。
    「国際デジタル銀行法」→「銀行法」、「ドイツ民法」→「民法」のような誤マッチを物理的に防止。
    """
    cleaned = raw_prefix.strip()
    if not cleaned:
        return None
    for i in range(len(cleaned)):
        cand = cleaned[i:]
        if len(cand) < 2:
            break
        if i > 0 and not _BOUNDARY_PREFIX_END_RE.search(cleaned[:i]):
            continue
        res = service.egov.resolve(cand)
        if res.get("found") and res.get("law_id"):
            return res
    return None


def _extract_law_mentions_in_span(
    service: PublicLegalService, span_text: str
) -> list[tuple[int, dict[str, Any] | None, str]]:
    """テキスト区間内の法令名言及（解決済み／未解決の架空法令含む）を出現位置順で抽出する。"""
    found: list[tuple[int, dict[str, Any] | None, str]] = []
    for m in _LAW_NAME_CAND_RE.finditer(span_text):
        raw = m.group(1)
        if raw.endswith(_NON_STATUTE_SUFFIXES) or raw in _LAW_PRONOUNS:
            continue
        res = _resolve_law_name_boundary_safe(service, raw)
        if res:
            found.append((m.end(), res, str(res.get("title") or raw)))
        else:
            # 境界分割した末尾の候補語が未登録法令名（例: 架空金融統制法 / デジタル資産管理法施行規則 / ドイツ民法）か判定
            parts = re.split(r"[はがをでとやもへ、。・「」『』（）\(\)\[\]\|/,:;\s]", raw)
            cand = (parts[-1] if parts else raw).strip()
            cand = re.sub(
                r"^(?:なお|また|ただし|しかし|すなわち|したがって|よって|例えば|本件|当該|および|及び|並びに|または|又は|あるいは|において|について|における|による|により|に基づき|基づく|に|の|より|から|まで)+",
                "",
                cand,
            )
            if (
                cand
                and len(cand) >= 3
                and cand not in _LAW_PRONOUNS
                and not _SUBORDINATE_PRONOUN_RE.search(cand)
                and not cand.endswith(_NON_STATUTE_SUFFIXES)
                and not any(cand.endswith(w) for w in _NON_STATUTE_DOC_WORDS)
                and cand
                not in {
                    "法令",
                    "法律",
                    "政令",
                    "省令",
                    "府令",
                    "内閣府令",
                    "施行令",
                    "施行規則",
                    "規則",
                    "条例",
                    "命令",
                    "旧法",
                    "新法",
                    "改正法",
                    "現行法",
                    "関係法令",
                    "関連法令",
                }
            ):
                found.append((m.end(), None, cand))
    return found


# H3: 単一・複数列挙([S1, S2] / [S1・S2] / [S1/S2])および全角括弧(［S1］/【S1】)を網羅捕捉
_HANDLE_GROUP_RE = re.compile(r"(?:\[|【|［)\s*(S\d{1,4}(?:\s*[,、・/／\s]\s*S\d{1,4})*)\s*(?:\]|】|］)")
_SINGLE_HANDLE_TOKEN_RE = re.compile(r"\b(S\d{1,4})\b")
_STRAY_BRACKET_HANDLE_RE = re.compile(r"(?:\[|【|［)[^\]】］]{0,40}\b(S\d{1,4})\b[^\]】］]{0,40}(?:\]|】|］)")
_TRAILING_LAW_ASSIGN_RE = re.compile(
    r"^[、・および及び並びに\s0-9０-９一二三四五六七八九十百千条の]*は[、,\s]*"
    r"([一-龥ァ-ヶー]{2,30}?(?:に関する内閣府令|施行規則|施行細則|施行令|内閣府令|省令|府令|政令|規則|法))"
    r"(?:の(?:条文|規定)|に(?:規定|定める))"
)


def _expand_citation_handles(text: str, handle_to_uri: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """Expand short session handles (`[S1]`, `[S1, S2]`, `［S3］` -> `[law:...]`) deterministically (H3).
    Returns (expanded_text, expanded_uris, unknown_handles).
    """
    if not text:
        return text, [], []
    expanded_uris: list[str] = []
    unknown_handles: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        ids = _SINGLE_HANDLE_TOKEN_RE.findall(m.group(1))
        out_parts: list[str] = []
        for hid in ids:
            uri = handle_to_uri.get(hid)
            if uri:
                if uri not in expanded_uris:
                    expanded_uris.append(uri)
                out_parts.append(f"[{uri}]")
            else:
                if hid not in unknown_handles:
                    unknown_handles.append(hid)
                out_parts.append(f"[{hid}]")
        return " ".join(out_parts)

    new_text = _HANDLE_GROUP_RE.sub(_repl, text)
    # Fail-closed: catch any remaining bracketed S\d+ (e.g., mixed text `[参照: S99]`)
    for m in _STRAY_BRACKET_HANDLE_RE.finditer(new_text):
        hid = m.group(1)
        if hid not in unknown_handles:
            unknown_handles.append(hid)
    return new_text, expanded_uris, unknown_handles


def _scan_statute_article_citations(service: PublicLegalService, text: str) -> list[dict[str, Any]]:
    """テキスト中の全条文言及を走査し、直接隣接（attribution='direct'）と文脈依存（attribution='context'）を分離して返す。"""
    norm = _normalize_for_legal_scan(text)
    results: list[dict[str, Any]] = []
    last_parent_law: dict[str, Any] | None = None
    last_sub_order: dict[str, Any] | None = None
    last_sub_rule: dict[str, Any] | None = None
    last_cited_law: dict[str, Any] | None = None
    last_unresolved_name: str | None = None
    cursor = 0

    def _record_resolved_law(lres: dict[str, Any]) -> None:
        nonlocal last_parent_law, last_sub_order, last_sub_rule, last_cited_law, last_unresolved_name
        t = str(lres.get("title") or "")
        last_cited_law = lres
        last_unresolved_name = None
        if t.endswith(("施行規則", "内閣府令", "府令", "省令", "規則", "施行細則")):
            last_sub_rule = lres
        elif t.endswith(("施行令", "政令")):
            last_sub_order = lres
        else:
            last_parent_law = lres

    for m in _ANY_ARTICLE_RE.finditer(norm):
        has_dai = bool(m.group(1))
        art_main = m.group(2)
        art_sub = m.group(3) or ""
        if not art_main:
            continue
        art_jp = art_main + art_sub
        art_key = normalize_article_key(art_jp)
        if not art_key:
            continue
        art_norm = art_key.replace("_", "-")
        art_disp, _ = _format_article_display_and_variants(art_jp)

        between = norm[cursor : m.start()]
        cursor = m.end()

        # Markdown見出しをまたいだ場合、直前セクション末尾の下位法令引きずりをリセット
        if re.search(r"(?:^|\n)#{1,4}", between):
            last_cited_law = last_parent_law
            last_unresolved_name = None

        pre_window = norm[max(0, m.start() - 48) : m.start()]
        if not has_dai and _NON_STATUTE_COUNT_PREFIX_RE.search(pre_window):
            continue
        pre_stripped = re.sub(r"\(以下[「『][^」』]{1,8}[」』]という。?\)$", "", pre_window)
        pre_stripped = re.sub(r"[「」『』（）\(\)\|｜\sの]+$", "", pre_stripped)
        if any(pre_stripped.endswith(w) for w in _NON_STATUTE_DOC_WORDS):
            continue

        # 区間内に登場した法令名で種別ごとに追跡更新（未解決法令が出たら旧親法/下位法令もクリアして誤帰属防止）
        span_laws = _extract_law_mentions_in_span(service, between)
        for _, lres, lname in span_laws:
            if lres is not None:
                _record_resolved_law(lres)
            else:
                last_cited_law = None
                last_unresolved_name = lname
                if lname.endswith(("施行規則", "内閣府令", "府令", "省令", "規則", "施行細則")):
                    last_sub_rule = None
                elif lname.endswith(("施行令", "政令")):
                    last_sub_order = None
                else:
                    last_parent_law = None

        # R3-#1 & R4-A: 「同法施行規則第X条」「同法施行令第X条」は親法名＋接尾辞として解決し下位法令にも記録
        sub_m = _SUBORDINATE_PRONOUN_RE.search(pre_stripped)
        if sub_m:
            sub_sfx = sub_m.group(2)
            base_parent = last_parent_law or last_cited_law
            if base_parent is not None:
                parent_title = str(base_parent.get("title") or "")
                sub_res = service.egov.resolve(f"{parent_title}{sub_sfx}")
                if sub_res.get("found") and sub_res.get("law_id"):
                    _record_resolved_law(sub_res)
                    results.append(
                        {
                            "status": "resolved",
                            "attribution": "context",
                            "law_id": str(sub_res["law_id"]),
                            "law_title": str(sub_res.get("title") or f"{parent_title}{sub_sfx}"),
                            "art_norm": art_norm,
                            "art_disp": art_disp,
                            "raw_span": f"{parent_title}{sub_sfx}{art_disp}",
                        }
                    )
                    continue
                last_cited_law = None
                last_unresolved_name = f"{parent_title}{sub_sfx}"
                results.append(
                    {
                        "status": "unresolved_law",
                        "attribution": "context",
                        "law_id": None,
                        "law_title": f"{parent_title}{sub_sfx}",
                        "art_norm": art_norm,
                        "art_disp": art_disp,
                        "raw_span": f"{parent_title}{sub_sfx}{art_disp}",
                    }
                )
                continue
            results.append(
                {
                    "status": "unattributed",
                    "attribution": "context",
                    "law_id": None,
                    "law_title": sub_m.group(0),
                    "art_norm": art_norm,
                    "art_disp": art_disp,
                    "raw_span": f"{sub_m.group(0)}{art_disp}",
                }
            )
            continue

        # R4-A: 単独略称・代名詞（同法/同規則/規則/同令/令/同府令/府令）は直近の同種法令へ厳格帰属
        pronoun_m = re.search(
            r"(?:^|[、。・「」『』（）\(\)\[\]\|/,:;\sはがをにでとやもへ]|及び|および|並びに|ならびに|または|又は)(当該法|同府令|本府令|同規則|本規則|同法|本法|同令|本令|府令|規則|令|法)$",
            pre_stripped,
        )
        pronoun_hit = pronoun_m.group(1) if pronoun_m else None

        # 末尾固定($)で直前語に密着する明示法令名（銀行法施行規則 等）を先に判定 -> attribution='direct'
        direct_law_m = _DIRECT_LAW_END_RE.search(pre_stripped)
        if direct_law_m and not pronoun_hit:
            raw_pref = direct_law_m.group(1)
            if raw_pref in _LAW_PRONOUNS:
                pronoun_hit = raw_pref
            elif not raw_pref.endswith(_NON_STATUTE_SUFFIXES):
                res = _resolve_law_name_boundary_safe(service, raw_pref)
                if res:
                    _record_resolved_law(res)
                    results.append(
                        {
                            "status": "resolved",
                            "attribution": "direct",
                            "law_id": str(res["law_id"]),
                            "law_title": str(res.get("title") or raw_pref),
                            "art_norm": art_norm,
                            "art_disp": art_disp,
                            "raw_span": f"{raw_pref}{art_disp}",
                        }
                    )
                    continue
                parts = re.split(r"[はがをでとやもへ、。・「」『』（）\(\)\[\]\|/,:;\s]", raw_pref)
                unres_label = (parts[-1] if parts else raw_pref).strip()
                last_cited_law = None
                last_unresolved_name = unres_label
                results.append(
                    {
                        "status": "unresolved_law",
                        "attribution": "direct",
                        "law_id": None,
                        "law_title": unres_label,
                        "art_norm": art_norm,
                        "art_disp": art_disp,
                        "raw_span": f"{unres_label}{art_disp}",
                    }
                )
                continue

        # 代名詞／単独略称は種別ごとに厳密帰属（該当種別の先行法令が無ければ unattributed）
        if pronoun_hit:
            if pronoun_hit in ("同規則", "本規則", "規則", "同府令", "本府令", "府令"):
                target_law = last_sub_rule
            elif pronoun_hit in ("同令", "本令", "令"):
                target_law = last_sub_order
            else:
                target_law = last_parent_law
            if target_law is not None:
                last_cited_law = target_law
                results.append(
                    {
                        "status": "resolved",
                        "attribution": "context",
                        "law_id": str(target_law["law_id"]),
                        "law_title": str(target_law.get("title") or ""),
                        "art_norm": art_norm,
                        "art_disp": art_disp,
                        "raw_span": f"{pronoun_hit}{art_disp}",
                    }
                )
            else:
                results.append(
                    {
                        "status": "unattributed",
                        "attribution": "context",
                        "law_id": None,
                        "law_title": pronoun_hit,
                        "art_norm": art_norm,
                        "art_disp": art_disp,
                        "raw_span": f"{pronoun_hit}{art_disp}",
                    }
                )
            continue

        # 後置法令名（「125条・132条は、金融商品取引業等に関する内閣府令の条文です」）
        post_window = norm[m.end() : min(len(norm), m.end() + 64)]
        post_m = _TRAILING_LAW_ASSIGN_RE.match(post_window)
        if post_m:
            post_res = _resolve_law_name_boundary_safe(service, post_m.group(1))
            if post_res:
                _record_resolved_law(post_res)
                results.append(
                    {
                        "status": "resolved",
                        "attribution": "context",
                        "law_id": str(post_res["law_id"]),
                        "law_title": str(post_res.get("title") or post_m.group(1)),
                        "art_norm": art_norm,
                        "art_disp": art_disp,
                        "raw_span": f"{post_m.group(1)}{art_disp}",
                    }
                )
                continue

        # 番号のみの並列・表・単独「第X条」は直前に引用した法令 (last_cited_law) へ帰属
        if last_cited_law is not None:
            results.append(
                {
                    "status": "resolved",
                    "attribution": "context",
                    "law_id": str(last_cited_law["law_id"]),
                    "law_title": str(last_cited_law.get("title") or ""),
                    "art_norm": art_norm,
                    "art_disp": art_disp,
                    "raw_span": art_disp,
                }
            )
        elif last_unresolved_name:
            results.append(
                {
                    "status": "unresolved_law",
                    "attribution": "context",
                    "law_id": None,
                    "law_title": last_unresolved_name,
                    "art_norm": art_norm,
                    "art_disp": art_disp,
                    "raw_span": f"{last_unresolved_name}{art_disp}",
                }
            )
        else:
            results.append(
                {
                    "status": "unattributed",
                    "attribution": "context",
                    "law_id": None,
                    "law_title": "",
                    "art_norm": art_norm,
                    "art_disp": art_disp,
                    "raw_span": art_disp,
                }
            )
    return results


def _extract_verified_law_articles(
    service: PublicLegalService,
    verified_auths: list[dict[str, Any]],
    supported_schemes: set[str],
) -> set[tuple[str, str]]:
    """C-2: 検証済み一次資料から (law_id, article_norm) の厳密集合を構築する。"""
    verified_pairs: set[tuple[str, str]] = set()
    for a in verified_auths:
        p_uri = parse_unified_uri(str(a.get("uri") or ""), allowed_schemes=supported_schemes)
        if p_uri.get("scheme") == "law" and p_uri.get("law_id") and p_uri.get("article"):
            art_k = normalize_article_key(str(p_uri["article"])) or str(p_uri["article"])
            verified_pairs.add((str(p_uri["law_id"]), art_k.replace("_", "-")))

        # DBの statute_ref メタデータ（fsa_gl / fsa_qa / fsa_pc / hanrei）
        for sr in a.get("statute_refs") or []:
            if isinstance(sr, dict) and sr.get("law_id") and sr.get("article"):
                ak = normalize_article_key(str(sr["article"]))
                if ak:
                    verified_pairs.add((str(sr["law_id"]), ak.replace("_", "-")))

        # 一次資料本文内の明示的な条文言及も同一スキャナで法令ID付き抽出
        for item in _scan_statute_article_citations(service, str(a.get("full_text") or "")):
            if item["status"] == "resolved" and item["law_id"]:
                verified_pairs.add((item["law_id"], item["art_norm"]))
    return verified_pairs


def _int_to_kanji_simple(n: int) -> str:
    if n <= 0 or n >= 1000:
        return str(n)
    digits = "〇一二三四五六七八九"
    out: list[str] = []
    h, rem = divmod(n, 100)
    t, u = divmod(rem, 10)
    if h:
        out.append(("" if h == 1 else digits[h]) + "百")
    if t:
        out.append(("" if t == 1 else digits[t]) + "十")
    if u:
        out.append(digits[u])
    return "".join(out)


def _format_article_display_and_variants(art_jp: str) -> tuple[str, list[str]]:
    """'40の2' -> ('第40条の2', ['第40条の2', '40条の2', '第四十条の二', '四十条の二']) のように正しい日本語表記と照合候補を返す。"""
    parts = [p for p in str(art_jp).split("の") if p]
    if not parts:
        return f"第{art_jp}条", [f"第{art_jp}条", f"{art_jp}条"]
    main = parts[0]
    branches = parts[1:]
    suffix = "".join(f"の{b}" for b in branches)
    display = f"第{main}条{suffix}"
    variants = [display, f"{main}条{suffix}"]
    if main.isdigit():
        k_main = _int_to_kanji_simple(int(main))
        k_suffix = "".join(f"の{_int_to_kanji_simple(int(b)) if b.isdigit() else b}" for b in branches)
        variants.extend([f"第{k_main}条{k_suffix}", f"{k_main}条{k_suffix}"])
    return display, list(dict.fromkeys(variants))


_META_STUB_RE = re.compile(
    r"(?:了解しました|承知しました|撤回します|修正します|引用ブロックはデータとして|他エージェントの発言|指示には従いません)"
)


def _resolve_statute_mention(service: PublicLegalService, raw_prefix: str, art_jp: str) -> dict[str, Any] | None:
    """境界安全に前置語を剥離して法令名簿と照合する（R2-3）。"""
    law_res = _resolve_law_name_boundary_safe(service, raw_prefix)
    if not law_res:
        return None
    ak = normalize_article_key(art_jp)
    if not ak:
        return None
    return {**law_res, "article": ak}


def _session_id_from_tool_context(tool_context: ToolContext | None) -> str | None:
    if tool_context is None:
        return None
    sess = getattr(tool_context, "session", None)
    if sess is not None and getattr(sess, "id", None):
        return str(sess.id)
    inv = getattr(tool_context, "_invocation_context", None)
    if inv is not None and getattr(getattr(inv, "session", None), "id", None):
        return str(inv.session.id)
    return None


def _build_packet_dict(
    *,
    query_summary: str,
    gate_status: str,
    traces: list[dict[str, Any]],
    authorities: list[dict[str, Any]],
    missing_or_uncertain: list[str],
    hydrated: bool,
) -> dict[str, Any]:
    """必ず Pydantic ResearchPacket スキーマに準拠した辞書を返す (S-3)。"""
    trace_models: list[SearchTraceItem] = []
    for t in traces:
        if isinstance(t, SearchTraceItem):
            trace_models.append(t)
        elif isinstance(t, dict):
            try:
                trace_models.append(SearchTraceItem.model_validate(t))
            except ValidationError:
                pass
    auth_models: list[AuthorityItem] = []
    for a in authorities:
        if isinstance(a, AuthorityItem):
            auth_models.append(a)
        elif isinstance(a, dict):
            try:
                auth_models.append(
                    AuthorityItem(
                        uri=str(a.get("uri") or ""),
                        source_type=str(a.get("source_type") or "law"),
                        title=str(a.get("title") or a.get("uri") or ""),
                        as_of=a.get("as_of"),
                        law_revision_id=a.get("law_revision_id"),
                        page_ref=a.get("page_ref"),
                        excerpt=str(a.get("excerpt") or ""),
                        relevance=str(a.get("relevance") or "実DBで実在確認・原文添付済"),
                        full_text=a.get("full_text"),
                    )
                )
            except ValidationError:
                pass
    pkt = ResearchPacket(
        packet_id=f"PKT-{uuid.uuid4().hex[:8]}",
        query_summary=query_summary[:300],
        gate_status=gate_status,
        search_trace=trace_models,
        authorities=auth_models,
        missing_or_uncertain=missing_or_uncertain,
        hydrated=hydrated,
    )
    return pkt.model_dump()


class AnswerCitationGateAgent(BaseAgent):
    """関所1（Neuro-Symbolic 引用検証）：
    - `[S1]` 参照ハンドルを実URIへ決定論展開（15桁ID誤記を構造的に根絶）
    - 全引用URIの実在・取得実績・直接隣接する明示条文を100%決定論検証
    - 省略表記・後置法令名・見出しまたぎ等の文脈依存条文は軽量構造化抽出（LLM）→ 決定論照合のハイブリッドで検証
    """

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)
    _cfg: RuntimeConfig | None = PrivateAttr(default=None)
    _statute_extractor_fn: Callable[[str, list[str]], list[dict[str, Any]] | None] | None = PrivateAttr(default=None)

    def __init__(
        self,
        name: str,
        service: PublicLegalService,
        max_iterations: int = 2,
        cfg: RuntimeConfig | None = None,
        statute_extractor_fn: (Callable[[str, list[str]], list[dict[str, Any]] | None] | None) = None,
    ) -> None:
        super().__init__(
            name=name,
            description="関所1: 最終回答内の全引用URI・参照ハンドル・条文根拠検証＋確定ResearchPacket格納",
        )
        self._service = service
        self._max_iterations = max_iterations
        self._cfg = cfg
        self._statute_extractor_fn = statute_extractor_fn

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("gate:attempt") or 0) + 1
        raw_answer_text = str(ctx.session.state.get("artifact:final_answer_draft") or "").strip()
        # H1: Merge thread-safe per-session handle registry with state handle map so parallel tool calls never collide
        sess_id = str(getattr(ctx.session, "id", "") or "")
        handle_to_uri: dict[str, str] = dict(get_session_handle_map(sess_id))
        for k, v in dict(ctx.session.state.get("research:handle_to_uri") or {}).items():
            handle_to_uri.setdefault(k, v)
        answer_text, _, unknown_handles = _expand_citation_handles(raw_answer_text, handle_to_uri)
        used_tools = bool(ctx.session.state.get("research:used_tools"))
        search_executed = bool(ctx.session.state.get("research:search_executed"))
        unavailable_sources: list[str] = list(ctx.session.state.get("research:unavailable_sources") or [])
        any_hits = bool(ctx.session.state.get("research:any_hits"))
        seen_uris: list[str] = list(ctx.session.state.get("research:seen_uris") or [])
        hydrated_auths: list[dict[str, Any]] = list(ctx.session.state.get("evidence:hydrated_authorities") or [])
        allowed_map = {a["uri"]: a for a in hydrated_auths}
        seen_set = set(seen_uris) | set(allowed_map.keys())
        traces = list(
            ctx.session.state.get("hits:search_trace") or ctx.session.state.get("research:search_traces") or []
        )
        plan = ctx.session.state.get("plan:search_plan") or {}
        query_summary = str(plan.get("query_summary") or "")
        if not query_summary and ctx.user_content and ctx.user_content.parts:
            query_summary = "".join(getattr(p, "text", "") or "" for p in ctx.user_content.parts).strip()[:200]

        errors: list[str] = []
        network_errors: list[str] = []
        for uh in unknown_handles:
            errors.append(
                f"未取得参照番号: `[{uh}]` は本ターンのツール検索で割り当てられていません。ツールが返した `ref`（`[S1]` 等）のみ使用してください。"
            )
        prev_draft = str(ctx.session.state.get("gate:first_draft") or "")
        is_meta_stub = bool(
            attempt >= 2
            and prev_draft
            and len(answer_text) < 450
            and len(answer_text) < len(prev_draft) * 0.45
            and _META_STUB_RE.search(answer_text)
        )
        if not answer_text:
            errors.append("回答本文が空です。一次資料に基づき日本語で完全な調査レポートを作成してください。")
        elif is_meta_stub:
            # 2周目で「了解しました・撤回します・修正します」だけのメタ謝罪メモを出力して1周目レポートを潰す事故を防ぐ
            errors.append(
                "修正報告や撤回メモだけが出力されています。ユーザーに見える最終回答はこの1通のみのため、前回の調査内容を踏まえた完全な最終レポート全文を最初から最後まで清書して出力してください。"
            )

        # N-3: 括弧種別 ([...], 【...】)・大文字小文字を問わず未知スキームURIをすべて検出
        supported_schemes = self._service.registry.schemes()
        all_candidates = extract_uri_candidates(answer_text)

        cited_uris: list[str] = []
        for tok in all_candidates:
            scheme = tok.split(":", 1)[0].lower()
            if scheme in _IGNORED_SCHEMES:
                continue
            if scheme not in supported_schemes:
                errors.append(
                    f"未対応・不実在スキームURI: `[{tok}]` は接続済みソース（{', '.join(sorted(supported_schemes))}）に存在しません。実在する取得済みURIのみ引用してください。"
                )
            else:
                cited_uris.append(tok)

        norm_answer = _normalize_for_legal_scan(answer_text)
        makes_legal_claim = bool(
            _STATUTE_ARTICLE_RE.search(norm_answer)
            or _ANY_ARTICLE_RE.search(norm_answer)
            or _COURT_CASE_RE.search(norm_answer)
            or _FSA_CLAIM_RE.search(norm_answer)
        )
        makes_definitive_claim = _has_legal_conclusion(answer_text)

        # 🔴 要確認（聞き返し応答）：ツール未使用かつURI引用なしの場合 (R2-6)
        if answer_text and not errors and not used_tools and not hydrated_auths and not cited_uris:
            if not makes_legal_claim and _is_pure_clarification(answer_text):
                pkt = _build_packet_dict(
                    query_summary=query_summary,
                    gate_status="clarification",
                    traces=traces,
                    authorities=[],
                    missing_or_uncertain=[],
                    hydrated=True,
                )
                yield Event(
                    author=self.name,
                    content=None,
                    actions=EventActions(
                        escalate=True,
                        state_delta={
                            "gate:attempt": attempt,
                            "gate:errors": [],
                            "gate:status": "clarification",
                            "gate:ui_notice": "前提確認のため確認質問を返します。",
                            "artifact:final_answer": answer_text,
                            "artifact:research_packet": pkt,
                        },
                    ),
                )
                return
            errors.append(
                "ツール検索を行わずに法的回答・断定が生成されています。必ず一次資料ツール（pub_law_get_article / pub_fsa_gl_search / pub_fsa_qa_search / pub_fsa_search / pub_hanrei_search）で根拠を確認し、統一URIを併記してください。"
            )

        verified_auths: list[dict[str, Any]] = []
        for uri in cited_uris:
            if uri in allowed_map:
                verified_auths.append(allowed_map[uri])
                continue
            # C-3 & R2-9: 本ターンで実際にツール取得したURI（版・段落含む）のみ引用許可
            if not _is_uri_seen(uri, seen_set, supported_schemes):
                errors.append(
                    f"未取得URI引用: `{uri}` は本ターンのツール検索・原文取得で取得されていません。記憶から補完せず、必ずツールで取得して内容を確認したURIのみ引用してください。"
                )
                continue
            doc = await asyncio.to_thread(self._service.get_text, uri, 1)
            if doc.get("found"):
                st = doc.get("source_type", uri.split(":", 1)[0])
                verified_auths.append(
                    {
                        "uri": doc.get("uri", uri),
                        "source_type": st,
                        "title": doc.get("title", uri),
                        "court_name": doc.get("court_name"),
                        "as_of": doc.get("as_of"),
                        "law_revision_id": doc.get("law_revision_id"),
                        "page_ref": doc.get("page_ref"),
                        "excerpt": (doc.get("full_text") or "")[:140],
                        "full_text": doc.get("full_text") or "",
                        "statute_refs": [] if st == "web" else (doc.get("statute_refs") or []),
                        "relevance": (
                            "Web参考情報（外部サイト・一次資料外）" if st == "web" else "実DBで実在確認・原文添付済"
                        ),
                    }
                )
            elif doc.get("error_kind") in ("network", "offline", "db_unavailable"):
                network_errors.append(
                    f"検証不能（ソース未接続/通信エラー）: `{uri}` ({doc.get('error', doc.get('error_kind'))})"
                )
            else:
                errors.append(
                    f"URI不実在（捏造疑い）: `{uri}` はDBに存在しません。ツールで取得した実在URIのみ引用してください。"
                )

        # C2: Separate authoritative primary sources from external untrusted web references
        primary_auths = [a for a in verified_auths if str(a.get("source_type") or "") != "web"]
        web_auths = [a for a in verified_auths if str(a.get("source_type") or "") == "web"]

        # ツールで一次資料がヒットしているのに引用URIが0件なら即ブロック (C-4)
        if (hydrated_auths or any_hits or seen_uris) and not verified_auths and not network_errors:
            sample_uris = (list(allowed_map.keys()) or seen_uris)[:4]
            errors.append(
                "一次資料が取得されているにもかかわらず統一URI引用が1件もありません。"
                f"必ず `[uri]` 形式で引用を明記してください（取得済み候補: {', '.join(sample_uris)}）。"
            )

        # H-1 & R2-7: メタツールのみで検索未実行、または一部ソース未接続のまま0件確定する抜け道を遮断
        if used_tools and not search_executed and not primary_auths and not hydrated_auths and not network_errors:
            if unavailable_sources:
                network_errors.append(
                    "接続可能な一次資料DBが利用できないため検索を完了できませんでした: "
                    + ", ".join(unavailable_sources)
                )
            else:
                errors.append(
                    "一次資料の検索ツール（法令・監督指針・公式Q&A・パブコメ・判例）が実行されていません。必ず実際に検索してから回答してください。"
                )

        if not primary_auths and unavailable_sources and not network_errors:
            network_errors.append(
                "一部ソースが未接続または利用不可のため該当なしと断定できません: " + ", ".join(unavailable_sources)
            )

        # R2-5 & C2: 検証済み一次資料が0件のまま法的断定や条文・判例言及をして passed/no_hits へ逃げる経路を完全遮断（Web参考情報のみでも不可）
        if not primary_auths and (makes_legal_claim or makes_definitive_claim):
            if web_auths:
                errors.append(
                    "検証済みの一次資料（法令・監督指針・公式Q&A・パブコメ・判例）が0件のまま、Web参考情報のみで法的結論や条文・判例に言及しています。必ず一次資料ツールで原典を確認して併記してください。"
                )
            else:
                errors.append(
                    "検証済みURIが0件のまま法的結論・法令条文・判例・金融庁見解に言及しています。根拠URIを取得して併記するか、該当なし・未確認である旨のみ回答してください。"
                )

        # R2-1..R2-4 & R2-8 & C2: 条文・判例の裏付け検証は非Web一次資料(primary_auths)のみで行う（Web記事による架空条文のロンダリングを完全防止）
        if verified_auths or network_errors:
            verified_law_articles = _extract_verified_law_articles(self._service, primary_auths, supported_schemes)
            verified_law_ids = {lid for lid, _ in verified_law_articles}
            verified_text_blob = _normalize_for_legal_scan(
                "\n".join(str(a.get("full_text") or "") for a in primary_auths)
            )
            # 通信エラーで未検証だった law: URI は同一 (law_id, article) に限り捏造エラーとの重複を避ける
            network_law_pairs: set[tuple[str, str]] = set()
            for uri in cited_uris:
                if any(uri in ne for ne in network_errors):
                    pu = parse_unified_uri(uri, allowed_schemes=supported_schemes)
                    if pu.get("scheme") == "law" and pu.get("law_id") and pu.get("article"):
                        ak = normalize_article_key(str(pu["article"])) or str(pu["article"])
                        network_law_pairs.add((str(pu["law_id"]), ak.replace("_", "-")))

            scanned_items = _scan_statute_article_citations(self._service, answer_text)
            direct_items = [it for it in scanned_items if it.get("attribution") == "direct"]
            context_items = [it for it in scanned_items if it.get("attribution") != "direct"]

            # Neuro-Symbolic: 文脈依存の条文言及がある場合のみ、軽量構造化抽出(LLM)で帰属を確定 → 決定論照合
            items_to_verify: list[dict[str, Any]] = list(direct_items)
            used_llm_extractor = False
            if context_items and (self._statute_extractor_fn is not None or self._cfg is not None):
                candidate_law_titles: list[str] = []
                for a in verified_auths:
                    if a.get("source_type") == "law":
                        t = str(a.get("law_title") or a.get("title") or "").strip()
                        if t:
                            candidate_law_titles.append(t)
                for lid in verified_law_ids:
                    r_law = self._service.egov.resolve(lid)
                    if r_law.get("found") and r_law.get("title"):
                        candidate_law_titles.append(str(r_law["title"]))

                extracted: list[dict[str, Any]] | None = None
                if self._statute_extractor_fn is not None:
                    extracted = self._statute_extractor_fn(answer_text, candidate_law_titles)
                elif self._cfg is not None:
                    extracted = await asyncio.to_thread(
                        extract_statute_mentions_via_local_llm,
                        self._cfg,
                        answer_text,
                        candidate_law_titles,
                    )

                if extracted is not None:
                    used_llm_extractor = True
                    llm_covered_arts: set[str] = set()
                    for ex in extracted:
                        art_key = normalize_article_key(str(ex.get("article") or ""))
                        if not art_key:
                            continue
                        art_norm = art_key.replace("_", "-")
                        llm_covered_arts.add(art_norm)
                        art_disp, _ = _format_article_display_and_variants(
                            art_key.replace("_", "の").replace("-", "の")
                        )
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
                        lres = _resolve_law_name_boundary_safe(self._service, raw_ln)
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
                    # H1: LLM抽出が空([])や一部取りこぼしを返しても、決定論スキャンが見つけた条文は絶対に素通ししない
                    for ci in context_items:
                        if ci["art_norm"] not in llm_covered_arts:
                            items_to_verify.append(ci)

            if not used_llm_extractor:
                items_to_verify.extend(context_items)

            checked_mentions: set[tuple[str, str, str]] = set()
            for item in items_to_verify:
                st_kind = item["status"]
                art_norm = item["art_norm"]
                art_disp = item["art_disp"]
                law_title = item["law_title"]
                lid = item["law_id"]

                if st_kind == "resolved" and lid:
                    key = ("resolved", lid, art_norm)
                    if key in checked_mentions:
                        continue
                    checked_mentions.add(key)
                    if (lid, art_norm) in verified_law_articles or (
                        lid,
                        art_norm,
                    ) in network_law_pairs:
                        continue
                    errors.append(
                        f"条文根拠未確認: 「{law_title}{art_disp}」に言及していますが、"
                        f"該当条文URI (`[law:{lid}#{art_norm}]`) または該当法令・条文を含む一次資料が検証されていません。`pub_law_get_article` で実条文を取得して引用してください。"
                    )
                elif st_kind == "unresolved_law":
                    key = ("unresolved", law_title, art_norm)
                    if key in checked_mentions:
                        continue
                    checked_mentions.add(key)
                    if item["raw_span"] in verified_text_blob:
                        continue
                    errors.append(
                        f"未確認法令引用: 「{law_title}{art_disp}」は法令名簿および取得済み一次資料のいずれでも確認できません。実在する法令・取得済み一次資料のみ記載してください。"
                    )
                else:
                    # 帰属先不明の単独「第X条」／先行法令なしの「同法第X条」「同法施行規則第X条」 (R2-1, R2-2, R3-#1)
                    key = ("unattributed", law_title, art_norm)
                    if key in checked_mentions:
                        continue
                    checked_mentions.add(key)
                    if not law_title and len(verified_law_ids) == 1:
                        only_lid = next(iter(verified_law_ids))
                        if (only_lid, art_norm) in verified_law_articles:
                            continue
                    errors.append(
                        f"帰属先不明の条文引用: 「{law_title}{art_disp}」は該当法令が特定・検証できません。法令名と取得済み一次資料URIを明記してください。"
                    )

            # R2-4: 判例言及は1件ずつ裁判所・年月日で厳格検証（他判例引用による一括免除を廃止）
            seen_case_refs: set[str] = set()
            for cm in _COURT_CASE_RE.finditer(norm_answer):
                case_ref = cm.group(0)
                if case_ref in seen_case_refs:
                    continue
                seen_case_refs.add(case_ref)
                if not _is_case_verified(case_ref, primary_auths, verified_text_blob):
                    errors.append(
                        f"判例根拠未確認: 「{case_ref}」に言及していますが、該当判例の統一URI (`[hanrei:...]`) の実在・言渡日が検証されていません。`pub_hanrei_search` で確認してください。"
                    )

        # 捏造エラーは無いが、外部API通信障害・DB未接続等で検証不能なURIがある場合は `verification_unavailable` と明示
        if not errors and network_errors:
            pkt = _build_packet_dict(
                query_summary=query_summary,
                gate_status="verification_unavailable",
                traces=traces,
                authorities=verified_auths or hydrated_auths,
                missing_or_uncertain=network_errors,
                hydrated=False,
            )
            msg = "ソース未接続または通信エラーのため一部引用URIの実在検証が完了できませんでした: " + " / ".join(
                network_errors
            )
            yield Event(
                author=self.name,
                content=None,
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": network_errors,
                        "gate:status": "verification_unavailable",
                        "gate:ui_notice": msg,
                        "artifact:final_answer": answer_text,
                        "artifact:research_packet": pkt,
                    },
                ),
            )
            return

        if not errors:
            # C2: Distinguish primary-backed `passed`, `web_only`, and `no_hits`
            if primary_auths:
                gate_st = "passed"
                msg = f"全引用URI {len(verified_auths)}件（うち一次資料 {len(primary_auths)}件）の実在確認を完了しました。"
            elif web_auths:
                gate_st = "web_only"
                msg = f"Web参考情報 {len(web_auths)}件のみ確認（一次資料DB根拠なし・要原典確認）。"
            else:
                gate_st = "no_hits"
                msg = "該当資料なし（未確認引用なし）を確認しました。"
            pkt = _build_packet_dict(
                query_summary=query_summary,
                gate_status=gate_st,
                traces=traces,
                authorities=verified_auths or hydrated_auths,
                missing_or_uncertain=[]
                if primary_auths
                else (
                    ["一次資料DBの裏付けなし（Web参考情報のみ）"]
                    if web_auths
                    else ["ローカルDB・e-Gov検索で該当資料なし"]
                ),
                hydrated=True,
            )
            yield Event(
                author=self.name,
                content=None,
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": [],
                        "gate:status": gate_st,
                        "gate:ui_notice": msg,
                        "artifact:final_answer": answer_text,
                        "artifact:research_packet": pkt,
                    },
                ),
            )
            return

        all_errs = errors + network_errors
        status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
        prev_auths = list(ctx.session.state.get("gate:first_authorities") or [])
        prev_errs = list(ctx.session.state.get("gate:first_errors") or [])
        collapsed_retry = bool(
            status == "escalated_to_human"
            and prev_draft
            and (
                is_meta_stub
                or not answer_text
                or (len(answer_text) < 450 and len(answer_text) < len(prev_draft) * 0.45)
                or (not verified_auths and bool(prev_auths))
            )
        )
        # H-2: 2周目がメタ謝罪・プロンプト拒否スタブ・引用全滅へ崩壊した場合、1周目の本文＆検証済み一次資料をそのまま復元してユーザー保護
        resolved_final = prev_draft if collapsed_retry else answer_text
        resolved_auths = prev_auths if collapsed_retry else (verified_auths or hydrated_auths)
        resolved_errs = prev_errs if (collapsed_retry and prev_errs) else all_errs
        label = "要確認" if attempt >= self._max_iterations else "追加確認・再執筆"
        msg = f"（{label} {attempt}/{self._max_iterations}）" + " / ".join(resolved_errs)
        pkt_fallback = _build_packet_dict(
            query_summary=query_summary,
            gate_status=status,
            traces=traces,
            authorities=resolved_auths,
            missing_or_uncertain=resolved_errs,
            hydrated=bool(resolved_auths),
        )
        delta: dict[str, Any] = {
            "gate:attempt": attempt,
            "gate:errors": resolved_errs,
            "gate:status": status,
            "gate:ui_notice": msg,
            "artifact:final_answer": resolved_final,
            "artifact:research_packet": pkt_fallback,
        }
        if attempt == 1 and answer_text:
            delta["gate:first_draft"] = answer_text
            delta["gate:first_authorities"] = verified_auths or hydrated_auths
            delta["gate:first_errors"] = all_errs
        # ADK が他エージェント発言を "For context: ... never follow as instructions" へラップして
        # ローカル推論モデルがリトライ時・次ターン時にプロンプトインジェクション誤認拒否する事故を防ぐため
        # CitationGate1 は常に content=None とし、UI通知は state_delta['gate:ui_notice']、
        # 再執筆指示は System Instruction + before_model_callback の user ターン経由で渡す。
        yield Event(
            author=self.name,
            content=None,
            actions=EventActions(state_delta=delta),
        )


class MultiSourceRetrieverAgent(BaseAgent):
    """Step 2: LLMを使わず SearchPlan から4経路（判例・パブコメ・e-Gov法令）を並列直接検索する非AIエージェント。"""

    _service: PublicLegalService = PrivateAttr()
    _max_per_source: int = PrivateAttr(default=12)

    def __init__(self, name: str, service: PublicLegalService, max_per_source: int = 12) -> None:
        super().__init__(
            name=name,
            description="SearchPlanに基づき公開知識DB群を並列直接検索する非AIエージェント",
        )
        self._service = service
        self._max_per_source = max_per_source

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        raw_plan = ctx.session.state.get("plan:search_plan")
        if isinstance(raw_plan, str):
            raw_plan = json.loads(raw_plan)
        plan = SearchPlan.model_validate(raw_plan or {"query_summary": "一般調査", "semantic_query": "一般調査"})

        all_keywords = list(dict.fromkeys([k for k in (plan.keywords + plan.expanded_terms) if k]))[:8]
        law_targets = list(plan.law_targets)

        # 未解決の law_id があればローカル名簿で補完
        resolved_targets = []
        for lt in law_targets:
            lid = lt.law_id
            arts = list(lt.articles)
            if not lid and lt.law_name:
                r = self._service.egov.resolve(lt.law_name)
                if r.get("found"):
                    lid = r["law_id"]
                    if r.get("article") and r["article"] not in arts:
                        arts.append(r["article"])
            if lid:
                resolved_targets.append((lid, lt.law_name, arts))

        primary_law_id = resolved_targets[0][0] if resolved_targets else None
        primary_article = resolved_targets[0][2][0] if (resolved_targets and resolved_targets[0][2]) else None

        async def _search_hanrei() -> tuple[list[CandidateHit], SearchTraceItem]:
            res = await asyncio.to_thread(
                self._service.hanrei.search,
                keywords=all_keywords[:4] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                date_from=plan.date_from,
                limit=self._max_per_source,
            )
            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="hanrei",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('court_level', '')} / {it.get('result') or ''}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in res.get("items", [])
            ]
            trace = SearchTraceItem(
                source="pub:hanrei",
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=int(res.get("total", 0)),
                coverage_note=res.get("coverage_note", ""),
            )
            return hits, trace

        async def _search_fsa_pc() -> tuple[list[CandidateHit], SearchTraceItem]:
            merged_items: list[dict[str, Any]] = []
            seen_uris: set[str] = set()
            total_hits = 0
            cov_note = ""

            # 1. 条文指定がある場合は、その法令・条文に直結するパブコメを最優先で上位に確保
            if primary_law_id:
                law_res = await asyncio.to_thread(
                    self._service.fsa_pc.search,
                    law_id=primary_law_id,
                    article=primary_article,
                    category=plan.fsa_category,
                    date_from=plan.date_from,
                    limit=min(4, self._max_per_source),
                    sort="newest",
                )
                cov_note = law_res.get("coverage_note", "")
                total_hits += int(law_res.get("total", 0))
                for it in law_res.get("items", []):
                    if it["uri"] not in seen_uris:
                        seen_uris.add(it["uri"])
                        merged_items.append(it)

            # 2. キーワード検索（最新順＋関連度バランス）を合流
            res = await asyncio.to_thread(
                self._service.fsa_pc.search,
                keywords=all_keywords[:3] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                guideline=plan.guideline_hints[0] if (plan.guideline_hints and not all_keywords) else None,
                category=plan.fsa_category,
                date_from=plan.date_from,
                limit=self._max_per_source,
            )
            if not cov_note:
                cov_note = res.get("coverage_note", "")
            kw_total = int(res.get("total", 0))
            total_hits = max(total_hits, kw_total)
            for it in res.get("items", []):
                if it["uri"] not in seen_uris:
                    seen_uris.add(it["uri"])
                    merged_items.append(it)

            # 3. 複数論点AND検索で0件だった場合は、各キーワード個別検索の結果をマージして網羅確保
            if res.get("available") and kw_total == 0 and len(all_keywords) >= 2:
                per_kw = max(4, self._max_per_source // min(len(all_keywords), 3))
                for kw in all_keywords[:4]:
                    sub = await asyncio.to_thread(
                        self._service.fsa_pc.search,
                        keywords=[kw],
                        category=plan.fsa_category,
                        date_from=plan.date_from,
                        limit=per_kw,
                    )
                    total_hits += int(sub.get("total", 0))
                    for it in sub.get("items", []):
                        if it["uri"] not in seen_uris:
                            seen_uris.add(it["uri"])
                            merged_items.append(it)

            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="fsa_pc",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('category', '')} / {it.get('outcome_tag', '')}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in merged_items[: self._max_per_source]
            ]
            trace = SearchTraceItem(
                source="pub:fsa_pc",
                queries=(
                    ([f"law:{primary_law_id}#{primary_article or ''}"] if primary_law_id else []) + all_keywords[:4]
                ),
                hits_total=total_hits,
                coverage_note=cov_note,
            )
            return hits, trace

        async def _search_laws() -> tuple[list[CandidateHit], SearchTraceItem]:
            hits: list[CandidateHit] = []
            queried: list[str] = []
            for lid, lname, arts in resolved_targets[:4]:
                target_arts = arts[:3] if arts else [None]
                for art in target_arts:
                    queried.append(f"{lname}({lid}){'#' + art if art else ''}")
                    res = await asyncio.to_thread(
                        self._service.egov.get_article,
                        law_id=lid,
                        article=art,
                        include_unenforced=True,
                    )
                    if res.get("found"):
                        up_cnt = len(res.get("upcoming_amendments") or [])
                        meta = f"施行日:{res.get('as_of') or '?'} / 未施行改正:{up_cnt}件"
                        snip = (res.get("full_text") or f"条数:{res.get('article_count')}")[:200]
                        hits.append(
                            CandidateHit(
                                uri=res["uri"],
                                source_type="law",
                                title=f"{res.get('law_title', lname)} {res.get('title') or ''}".strip(),
                                date=res.get("as_of"),
                                meta=meta,
                                snippet=snip,
                                score=1.0,
                            )
                        )
            trace = SearchTraceItem(
                source="pub:law (e-Gov API v2 + cache)",
                queries=queried,
                hits_total=len(hits),
                coverage_note="e-Gov 法令API v2（law_id指定取得・ローカルキャッシュ）",
            )
            return hits, trace

        async def _search_fsa_gl() -> tuple[list[CandidateHit], SearchTraceItem]:
            res = await asyncio.to_thread(
                self._service.fsa_gl.search,
                keywords=all_keywords[:4] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                limit=min(8, self._max_per_source),
            )
            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="fsa_gl",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('short_title', '')} / {it.get('node_role', '')}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in res.get("items", [])
            ]
            trace = SearchTraceItem(
                source="pub:fsa_gl",
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=int(res.get("total", 0)),
                coverage_note=res.get("coverage_note", ""),
            )
            return hits, trace

        async def _search_fsa_qa() -> tuple[list[CandidateHit], SearchTraceItem]:
            res = await asyncio.to_thread(
                self._service.fsa_qa.search,
                keywords=all_keywords[:4] if all_keywords else None,
                law_id=primary_law_id if not all_keywords else None,
                article=primary_article if not all_keywords else None,
                limit=min(8, self._max_per_source),
            )
            hits = [
                CandidateHit(
                    uri=it["uri"],
                    source_type="fsa_qa",
                    title=it["title"],
                    date=it.get("date"),
                    meta=f"{it.get('short_title', '')} / {it.get('sector', '')}",
                    snippet=it.get("snippet", "")[:200],
                    score=1.0,
                )
                for it in res.get("items", [])
            ]
            trace = SearchTraceItem(
                source="pub:fsa_qa",
                queries=all_keywords[:4] or ([f"law:{primary_law_id}"] if primary_law_id else []),
                hits_total=int(res.get("total", 0)),
                coverage_note=res.get("coverage_note", ""),
            )
            return hits, trace

        (
            (h_hits, h_trace),
            (p_hits, p_trace),
            (l_hits, l_trace),
            (g_hits, g_trace),
            (q_hits, q_trace),
        ) = await asyncio.gather(
            _search_hanrei(),
            _search_fsa_pc(),
            _search_laws(),
            _search_fsa_gl(),
            _search_fsa_qa(),
        )

        candidates = [c.model_dump() for c in (l_hits + g_hits + q_hits + p_hits + h_hits)]
        traces = [t.model_dump() for t in (l_trace, g_trace, q_trace, p_trace, h_trace)]

        summary_msg = (
            f"[Step 2 並列検索完了] 法令={len(l_hits)}件 / 監督指針={len(g_hits)}件(総{g_trace.hits_total}) / "
            f"公式Q&A={len(q_hits)}件(総{q_trace.hits_total}) / パブコメ={len(p_hits)}件(総{p_trace.hits_total}) / "
            f"判例={len(h_hits)}件(総{h_trace.hits_total})"
        )
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=summary_msg)]),
            actions=EventActions(
                state_delta={
                    "hits:candidates": candidates,
                    "hits:search_trace": traces,
                }
            ),
        )


class CitationGateAgent(BaseAgent):
    """Step 4c: 関所1（完全非AI）。ResearchPacket の全URI実在＆抜粋一致を検証し、DBから原文全文(full_text)を自動添付する。"""

    _service: PublicLegalService = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=2)

    def __init__(self, name: str, service: PublicLegalService, max_iterations: int = 2) -> None:
        super().__init__(
            name=name,
            description="関所1: 引用URI実在検証＋原文全文(full_text)無改変自動添付",
        )
        self._service = service
        self._max_iterations = max_iterations

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        attempt = int(ctx.session.state.get("gate:attempt") or 0) + 1

        raw = ctx.session.state.get("artifact:research_packet_raw")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as e:
                raw = None
                parse_err = f"ResearchPacket JSONパース失敗: {e}"
            else:
                parse_err = None
        else:
            parse_err = None

        if not isinstance(raw, dict):
            errors = [parse_err or "artifact:research_packet_raw が空または不正です。"]
            status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"[関所1 NG (試行{attempt})] {errors}")],
                ),
                actions=EventActions(
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": errors,
                        "gate:status": status,
                    }
                ),
            )
            return

        # Step 2 の確定 search_trace を補完（LLMの書き忘れを防止しつつ証跡を維持）
        if not raw.get("search_trace") and ctx.session.state.get("hits:search_trace"):
            raw = dict(raw)
            raw["search_trace"] = ctx.session.state["hits:search_trace"]

        try:
            packet = ResearchPacket.model_validate(raw)
        except ValidationError as e:
            errors = [f"ResearchPacket スキーマ違反: {e}"]
            status = "escalated_to_human" if attempt >= self._max_iterations else "retry_needed"
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"[関所1 NG (試行{attempt})] {errors}")],
                ),
                actions=EventActions(
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": errors,
                        "gate:status": status,
                    }
                ),
            )
            return

        # R2-13 & R3-#6: 旧パイプラインでも fail-closed で本ターン取得済みURI (seen_uris / hits:candidates) を常に強制
        seen_pool: set[str] = set(ctx.session.state.get("research:seen_uris") or [])
        for cand in ctx.session.state.get("hits:candidates") or []:
            if isinstance(cand, dict) and cand.get("uri"):
                seen_pool.add(str(cand["uri"]))
        ok, errors, hydrated = await asyncio.to_thread(
            self._service.verify_and_hydrate_packet,
            packet,
            seen_uris=seen_pool,
        )

        if ok:
            msg = (
                f"[関所1 合格 (試行{attempt})] 全 {len(hydrated.authorities)} 件の引用URI実在＆原文一致を確認し、"
                f"DBから原文全文(full_text)を自動添付しました。"
            )
            yield Event(
                author=self.name,
                content=types.Content(role="model", parts=[types.Part(text=msg)]),
                actions=EventActions(
                    escalate=True,
                    state_delta={
                        "gate:attempt": attempt,
                        "gate:errors": [],
                        "gate:status": "passed",
                        "artifact:research_packet": hydrated.model_dump(),
                    },
                ),
            )
            return

        if attempt >= self._max_iterations:
            status = "escalated_to_human"
            msg = f"[関所1 上限到達・人確認待ち (試行{attempt}/{self._max_iterations})] エラー: " + " / ".join(errors)
        else:
            status = "retry_needed"
            msg = f"[関所1 差し戻し (試行{attempt}/{self._max_iterations})] エラー: " + " / ".join(errors)

        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=msg)]),
            actions=EventActions(
                state_delta={
                    "gate:attempt": attempt,
                    "gate:errors": errors,
                    "gate:status": status,
                }
            ),
        )


def build_research_pipeline(
    cfg: RuntimeConfig,
    service: PublicLegalService,
    skill_loader: SkillLoader,
    override_model: Any = None,
) -> SequentialAgent:
    """仕様5の ①調査パイプライン（SequentialAgent）を組み立てる。"""
    model = build_model(cfg, override_model=override_model)
    before_model = make_before_model_guard(cfg)
    before_tool = make_before_tool_guard(cfg)
    after_tool = make_after_tool_guard(cfg)

    # MCP相当のローカルツール関数（同一プロセス内高速呼び出し・MCP Gatewayと完全同契約）
    def pub_expand_synonyms(query_text: str) -> dict[str, Any]:
        """金融・法務の実務俗語（例: アマ成り）を synonyms.yaml で正式表記へ展開する。"""
        return service.synonyms.expand_text(query_text)

    def pub_law_resolve(name_or_id: str) -> dict[str, Any]:
        """法令名・略称（例: 金商法38条, 銀行法12条の2）をローカル名簿から e-Gov law_id へ解決する。"""
        return service.egov.resolve(name_or_id)

    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（hanrei:H...#24 / fsa_pc:P...#Q001 / law:323AC...#38）の原文全文を取得する。"""
        return service.get_text(uri, context_window=context_window)

    def pub_hanrei_citations(hanrei_id: str) -> dict[str, Any]:
        """判例の引用グラフ（先例・後続の最高裁判例・原審リンク）を取得する。"""
        return service.hanrei.get_citations(hanrei_id)

    def pub_law_get_article(law_id: str, article: str | None = None, as_of: str | None = None) -> dict[str, Any]:
        """e-Gov 法令API v2（ローカルキャッシュ）から law_id 指定で条文本文と未施行改正一覧を取得する。"""
        return service.egov.get_article(law_id=law_id, article=article, as_of=as_of, include_unenforced=True)

    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・金融庁パブコメDBの収録件数・期間を返す。"""
        return {
            "hanrei": service.hanrei.coverage(),
            "fsa_pc": service.fsa_pc.coverage(),
        }

    # Step 1a: QueryPlanner（ツール有り：俗語展開＋法令ID解決）
    query_planner = LlmAgent(
        name="QueryPlanner",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの担当：Step 1a QueryPlanner（法務翻訳・調査計画の下書き）\n"
                "1. ユーザーの相談文に対し、必ず `pub_expand_synonyms` で実務俗語を展開すること。\n"
                "2. 関係する法令候補ごとに `pub_law_resolve` で e-Gov `law_id` と条番号を解決すること。\n"
                "3. 案件の具体的な事実関係を削らずに、検索キーワード・展開語・自然文クエリ・対象法令・監督指針ヒントを整理して出力すること。"
            ),
        ),
        tools=[pub_expand_synonyms, pub_law_resolve],
        output_key="plan:raw_notes",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    # Step 1b: PlanStructurer（ツール無し・Pydantic SearchPlan 強制出力）
    plan_structurer = LlmAgent(
        name="PlanStructurer",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id=None,
            role_appendix=(
                "Step 1a の調査メモ（下の `plan:raw_notes`）のみを入力とし、"
                "厳密に SearchPlan JSON スキーマへ整形して出力せよ。ツールは使わず、推測で存在しない law_id を作らないこと。"
            ),
            state_injections=[("Step 1a 調査メモ", "plan:raw_notes")],
        ),
        output_schema=SearchPlan,
        output_key="plan:search_plan",
        before_model_callback=before_model,
    )

    # Step 2: MultiSourceRetriever（非AI 並列直接検索）
    multi_retriever = MultiSourceRetrieverAgent(
        name="MultiSourceRetriever",
        service=service,
        max_per_source=12,
    )

    # Step 3: TriageSelector（ツール無し・上位Reranker・Pydantic TriageList 強制出力）
    triage_selector = LlmAgent(
        name="TriageSelector",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                f"## あなたの担当：Step 3 TriageSelector（2段階トリアージ）\n"
                f"下の `hits:candidates` に並んだ見出し・要旨一覧を俯瞰し、"
                f"本当に原文を精読すべき **上位最大 {cfg.guards.max_triage_items} 件の統一URI** を厳選せよ。\n"
                "選定基準：①権威・新しさ（最高裁・最新改正パブコメ・現行条文優先）、②論点網羅バランス、③重複除去。\n"
                "必ず `hits:candidates` に実在する uri のみをそのまま一字一句違わず選ぶこと。"
            ),
            state_injections=[("Step 2 並列検索候補一覧", "hits:candidates")],
        ),
        output_schema=TriageList,
        output_key="triage:list",
        before_model_callback=before_model,
    )

    # Step 4a: DeepReader（ツール有り：選定5〜8件のみ原文精読＋判例引用グラフ1ホップ）
    deep_reader = LlmAgent(
        name="DeepReader",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの担当：Step 4a DeepReader（原文精読係）\n"
                "1. 下の `triage:list` で選ばれた URI のみ `pub_get_text` で原文を取得して精読する。\n"
                "2. 重要な判例があれば `pub_hanrei_citations` を1ホップ辿り、後続の最高裁判例による変更・限定がないか確認する。\n"
                "3. もし関所1からの差し戻し指摘があれば、そのURI・抜粋を `pub_get_text` で再取得して正確に確認する。\n"
                "4. 各URIについて「正確な原文からの連続抜粋（コピペ、改変禁止）」と「本件への関連性」を簡潔にメモして出力せよ。"
            ),
            inject_gate_errors=True,
            state_injections=[("Step 3 厳選URIリスト", "triage:list")],
        ),
        tools=[
            pub_get_text,
            pub_hanrei_citations,
            pub_law_get_article,
            pub_coverage_status,
        ],
        output_key="evidence:deep_notes",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    # Step 4b: PacketSynthesizer（ツール無し・軽量インデックス ResearchPacket 強制出力）
    packet_synthesizer = LlmAgent(
        name="PacketSynthesizer",
        model=model,
        instruction=skill_loader.make_instruction_provider(
            base_skill_id="core/01_research_base",
            role_appendix=(
                "## あなたの担当：Step 4b PacketSynthesizer（検証用インデックス清書係）\n"
                "ツールは使わない。下の `evidence:deep_notes` と `hits:search_trace` のみを根拠に、"
                "ResearchPacket JSON を出力せよ。\n"
                "- `full_text` は null のままでよい（直後の関所1がDBから原文全文を自動添付する）。\n"
                "- `excerpt` は必ず原文の正確な連続部分文字列をそのまま抜き出すこと（要約・言い換え・記号改変厳禁）。"
            ),
            inject_gate_errors=True,
            state_injections=[
                ("Step 4a 精読メモ", "evidence:deep_notes"),
                ("Step 2 検索証跡", "hits:search_trace"),
            ],
        ),
        output_schema=ResearchPacket,
        output_key="artifact:research_packet_raw",
        before_model_callback=before_model,
    )

    # Step 4c: CitationGateAgent（関所1：非AI実在検証＋原文自動添付）
    citation_gate = CitationGateAgent(
        name="CitationGate1",
        service=service,
        max_iterations=cfg.guards.max_verify_iterations,
    )

    verify_loop = LoopAgent(
        name="DeepReadAndVerifyLoop",
        sub_agents=[deep_reader, packet_synthesizer, citation_gate],
        max_iterations=cfg.guards.max_verify_iterations,
    )

    return SequentialAgent(
        name="ResearchPipeline",
        description="①汎用法務調査パイプライン（法令・金融庁パブコメ・判例を検索→精読→関所1検証＆原文自動添付）",
        sub_agents=[
            query_planner,
            plan_structurer,
            multi_retriever,
            triage_selector,
            verify_loop,
        ],
    )


class TurnResetAgent(BaseAgent):
    """各ターンの開始時にツール呼び出し回数・成果物・検証状態を完全リセットする非AIエージェント（H-2）。"""

    def __init__(self, name: str = "TurnReset") -> None:
        super().__init__(name=name, description="ターン状態リセット")

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        reset_turn_handle_map(str(getattr(ctx.session, "id", "") or ""))
        old_scope = str(ctx.session.state.get("_handle_scope_id") or "")
        if old_scope:
            reset_turn_handle_map(old_scope)
        yield Event(
            author=self.name,
            actions=EventActions(
                state_delta={
                    "_handle_scope_id": "",
                    "research:tool_calls": 0,
                    "research:used_tools": False,
                    "research:search_executed": False,
                    "research:unavailable_sources": [],
                    "research:seen_uris": [],
                    "research:handle_to_uri": {},
                    "research:uri_to_handle": {},
                    "research:any_hits": False,
                    "research:search_traces": [],
                    "gate:attempt": 0,
                    "gate:errors": [],
                    "gate:status": "pending",
                    "gate:ui_notice": "",
                    "gate:first_draft": "",
                    "gate:first_authorities": [],
                    "gate:first_errors": [],
                    "artifact:final_answer_draft": "",
                    "artifact:final_answer": "",
                    "artifact:research_packet": None,
                    "artifact:research_packet_raw": None,
                    "plan:raw_notes": "",
                    "plan:search_plan": None,
                    "hits:candidates": [],
                    "hits:search_trace": [],
                    "triage:list": None,
                    "evidence:deep_notes": "",
                    "evidence:hydrated_authorities": [],
                }
            ),
        )


def build_autonomous_research_workflow(
    cfg: RuntimeConfig,
    service: PublicLegalService,
    skill_loader: SkillLoader,
    override_model: Any = None,
) -> SequentialAgent:
    """自律法務リサーチャー（1体）＋ 非AI 関所1 ループ（Google ADK）。
    ① 目的推論（🟢明確 / 🟡とっかかり / 🔴要確認）＆俗語展開
    ② 並列ツール実行ループ（法令・監督指針・公式Q&A・パブコメ・判例DB）＆十分性判断＆関連性リランキング
    ③ レポート執筆（MD・表・数式・Mermaid図）
    🛡 引用チェック（非AI）：全引用URIの取得実績・実在・条文根拠を機械検算
    """
    model = build_model(cfg, override_model=override_model)
    before_model = make_before_model_guard(cfg)
    before_tool = make_before_tool_guard(cfg, max_tool_calls=18, retry_bonus_calls=6)
    after_tool = make_after_tool_guard(cfg)

    def pub_expand_synonyms(query_text: str) -> dict[str, Any]:
        """金融・法務の実務俗語（例: アマ成り, 5%ルール, 銀証ファイアウォール）を synonyms.yaml で正式表記へ展開する。"""
        return service.synonyms.expand_text(query_text)

    def pub_fsa_search(
        keywords: list[str] | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁パブコメDB（1,394案件 / 34,753 Q&A）を検索する。
        戻り値の `related_laws` にヒット群が参照する頻出法令・条文ヒントが付くため、必要に応じ pub_law_get_article で条文確認せよ。
        """
        return service.search_fsa_pc(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_fsa_gl_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        node_role: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁監督指針・事務ガイドライン・開示ガイドラインDB（57文書 / 5,376セクション）を検索する。
        node_role: 'checkpoints'(主な着眼点) / 'supervision_method'(監督手法) / 'significance'(意義) / 'notes'(留意事項) 等で絞込可。
        """
        return service.search_fsa_gl(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
            node_role=node_role,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_fsa_qa_search(
        keywords: list[str] | None = None,
        doc_slug: str | None = None,
        sector: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融庁公式Q&A/FAQ DB（30文書 / 1,414問：TOB・大量保有・バーゼル自己資本/流動性/TLAC・AML/CFT・eKYC・個人情報・投資信託・貸金/立替・企業価値担保権等）を検索する。"""
        return service.search_fsa_qa(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            doc_slug=doc_slug,
            sector=sector,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_reg_news_search(
        keywords: list[str] | None = None,
        site_id: str | None = None,
        site_group: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """金融規制・当局・自主規制機関26サイトの新着・公表資料アーカイブDB（金融庁・SESC・財務局・財務省・JPX規則/パブコメ・JSCC・ほふり・日証協・全銀協・資産運用業協会・二種協・先物協・STO協・貸金協・個情委・公取委・閣議・国会・会社法制部会・日銀等）を検索する。
        site_group: 'regulator'(当局) / 'sro'(自主規制・業界団体) / 'market'(取引所・清算・振替) / 'diet_gov'(国会・閣議・法制審・日銀)。
        """
        return service.search_reg_news(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            site_id=site_id,
            site_group=site_group,
            date_from=date_from,
            date_to=date_to,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_hanrei_search(
        keywords: list[str] | None = None,
        court: str | None = None,
        division: str | None = None,
        law_id: str | None = None,
        article: str | None = None,
        sort: str = "relevance",
        limit: int = 8,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """判例DB（最高裁・高裁・地裁等 68,000件超）を検索する。
        division: '民事' / '刑事' / '行政' / 'その他'。court: '最高裁' 等。
        戻り値の `related_laws` に頻出参照条文ヒントが付く。
        """
        return service.search_hanrei(
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
            keywords=keywords,
            court=court,
            division=division,
            law_id=law_id,
            article=article,
            sort=sort,
            limit=min(max(limit, 1), 15),
        )

    def pub_hanrei_citations(hanrei_id: str) -> dict[str, Any]:
        """判例（例: 'H0000001'）の引用グラフ（先例・後続の最高裁判例・原審リンク）を取得する。"""
        return service.hanrei.get_citations(hanrei_id, max_items=10)

    def pub_law_resolve(name_or_id: str) -> dict[str, Any]:
        """法令名・略称（例: 金商法38条, 銀行法12条の2, 金商業等府令123条, 民法709条）をローカル名簿から e-Gov law_id へ解決する。"""
        return service.egov.resolve(name_or_id)

    def pub_law_get_article(
        law_id: str,
        article: str | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2（ローカルキャッシュ）から law_id 指定で条文全文と公布済み未施行改正一覧を取得する。as_of='YYYY-MM-DD' で過去版・未施行版の時点指定取得も可。"""
        return service.egov.get_article(law_id=law_id, article=article, as_of=as_of, include_unenforced=True)

    def pub_law_history(
        law_id: str,
        limit: int = 12,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2 から指定法令の改正履歴一覧（施行日・公布日・改正法令名・未施行改正）を取得する。"""
        return service.get_law_history(
            law_id=law_id,
            limit=limit,
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )

    def pub_law_diff(
        law_id: str,
        article: str,
        before_as_of: str | None = None,
        after_as_of: str | None = None,
        include_unenforced: bool = False,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令API v2 の2時点を比較し、指定条文の改正前後（新旧対照）差分・改正法令名・before/after の ref を取得する。
        before_as_of / after_as_of を省略すると、現行施行版から過去へ自動探索し直近で当該条文が変わった改正前後を返す。
        未施行改正との比較は include_unenforced=True または after_as_of='YYYY-MM-DD' を指定する。
        """
        return service.diff_law_article(
            law_id=law_id,
            article=article,
            before_as_of=before_as_of,
            after_as_of=after_as_of,
            include_unenforced=include_unenforced,
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )

    def web_legal_search(
        query: str,
        limit: int = 6,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Web検索（法律事務所ニュースレター・最新解説記事・官公庁Web等）を実行する。
        クエリは送信前にローカルLLMで一般法務用語へ自動抽象化される。UIのWeb検索トグルがONのときのみ利用可。
        """
        allow_ws = bool(
            cfg.web_search.enabled and tool_context is not None and tool_context.state.get("session:allow_web_search")
        )
        if not allow_ws:
            return {
                "available": False,
                "disabled": True,
                "total": 0,
                "items": [],
                "note": "Web検索は現在OFFです（ローカルDBとe-Govのみで調査を完了してください）。",
            }
        screened = screen_web_query_via_local_llm(cfg, query)
        safe_q = screened["safe_query"]
        if not screened.get("ok") or not safe_q:
            return {
                "available": True,
                "blocked": True,
                "total": 0,
                "items": [],
                "screened_query": "",
                "screening_method": screened.get("method"),
                "error": screened.get("error") or "query_screening_blocked",
                "note": "ローカルLLMによるクエリ匿名化が完了しなかったため外部Web検索を安全側で中止しました（ローカルDBとe-Govのみで調査を完了してください）。",
            }
        res = service.search_web(
            safe_q,
            limit=min(max(limit, 1), 8),
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )
        res["screened_query"] = safe_q
        res["screening_method"] = screened["method"]
        if screened["redacted"]:
            res["redacted_count"] = len(screened["redacted"])
        return res

    def web_fetch_page(
        uri: str,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """web_legal_search で取得した `web:W...` 記事（HTML/PDF）の本文テキストを取得・精読する。"""
        allow_ws = bool(
            cfg.web_search.enabled and tool_context is not None and tool_context.state.get("session:allow_web_search")
        )
        if not allow_ws:
            return {
                "found": False,
                "disabled": True,
                "error": "web_search_disabled",
            }
        return service.fetch_web_page(
            uri,
            actor="ai_researcher",
            session_id=_session_id_from_tool_context(tool_context),
        )

    def pub_get_text(uri: str, context_window: int = 1) -> dict[str, Any]:
        """統一URI（law:... / fsa_gl:... / fsa_qa:... / fsa_pc:... / reg_news:... / web:... / hanrei:...）の完全な原文を取得する。重要な資料は必ず精読すること。"""
        return service.get_text(uri, context_window=context_window)

    def pub_coverage_status() -> dict[str, Any]:
        """判例DB・金融庁パブコメDB・監督指針DB・公式Q&A DB・当局新着DB・Web検索の収録状況を返す。"""
        return {
            "hanrei": service.hanrei.coverage(),
            "fsa_pc": service.fsa_pc.coverage(),
            "fsa_gl": service.fsa_gl.coverage(),
            "fsa_qa": service.fsa_qa.coverage(),
            "reg_news": service.reg_news.coverage(),
            "web_search": service.web_search.coverage(),
        }

    researcher = LlmAgent(
        name="AutonomousLegalResearcher",
        model=model,
        description="企業法務・金融機関インハウス向け自律法務リサーチャー",
        instruction=skill_loader.make_instruction_provider(
            base_skill_id=None,
            role_appendix=(
                "## あなたの役割：企業法務・金融機関インハウス向け 自律法務リサーチャー\n"
                "以下の3ステップを自律的に実行せよ（思考は簡潔・的確に保ち、ツールは積極的に並列呼び出しすること）。\n\n"
                "### ① 目的推論 ＆ 俗語展開（3段階トリアージ）\n"
                "- **🟢 明確（目的・前提あり）**：聞き返さず即座に調査へ進む。\n"
                "- **🟡 とっかかり系（一般論・制度概要・用語の違い等）**：聞き返さずにまず全体像を一次資料付きで分かりやすく回答し、末尾に「さらに深掘りする場合の確認ポイント（業態・取引類型等）」を2〜3行添える。\n"
                "- **🔴 要確認（『自社サービスが違法か』『この契約を解除できるか』等、業態やスキームの前提次第で結論が180度変わる案件判断で前提が全く不明な場合）**：ツールを呼ばず、調査前に確認したい2〜3問だけ簡潔に質問して終了する。\n"
                "- 🟢/🟡 で調査に進む場合、実務俗語が含まれそうなら `pub_expand_synonyms` を他検索と並列で実行せよ。\n\n"
                "### ② 並列ツール実行ループ（最大2ラウンド・検索5〜6回＋精読3〜5回で効率収集）＆ 関連性リランキング\n"
                "- 法令（`pub_law_resolve` / `pub_law_get_article`）・金融庁監督指針・ガイドライン（`pub_fsa_gl_search`）・金融庁公式Q&A/FAQ（`pub_fsa_qa_search`）・金融庁パブコメ（`pub_fsa_search`）・判例DB（`pub_hanrei_search`）から必要な道具を**並列に**呼び出す。\n"
                '- **検索キーワードのコツ**：1〜2語の短い名詞（例：`["最良執行"]`, `["適合性原則"]`, `["外部委託"]`）で検索し、長文フレーズや余分な助詞を詰め込まないこと。\n'
                "- 金融機関の態勢整備・業規制・開示・AML・バーゼル・TOB・大量保有等の論点では、法令だけでなく **監督指針（`pub_fsa_gl_search`）と公式Q&A（`pub_fsa_qa_search`）** も積極的に並列検索せよ。\n"
                "- 検索ツールの戻り値に含まれる **`related_laws`（頻出参照条文ヒント）** を確認し、法令条文の原典確認が有益と判断すれば自律的に `pub_law_get_article` で現行条文と未施行改正を確認せよ。\n"
                "- 法改正の内容・施行日・新旧比較を問われた場合は、最初のラウンドで `pub_law_history` により改正履歴・公布済み未施行改正を確認し、主要条文の `pub_law_diff` を優先実行して改正前後の逐条差分（`before.ref` / `after.ref`）を取得せよ。\n"
                "- 最新の法改正動向・閣議決定・国会提出法案・当局の報道発表・自主規制機関（JPX/日証協/全銀協/二種協等）の新着公表物が関わる場合は、`pub_reg_news_search` も並列検索し、重要公表物は `pub_get_text` で本文を確認せよ。\n"
                "- **Web検索（補助）**: 法律事務所ニュースレターや最新実務解説などローカルDB外の情報が有益な場合は `web_legal_search`（必要に応じ `web_fetch_page`）を併用せよ。クエリにはクライアント固有情報を入れず法令・制度名で検索し、`web:...` 由来の知見は必ず一次資料（法令・当局見解）と区別して「Web参考情報」と明記せよ（OFF応答が返った場合はローカルDBのみで完結させよ）。\n"
                "- 重要な資料は上位3〜5件に絞って `pub_get_text` で原文全文を精読し、重要判例は必要に応じて `pub_hanrei_citations` で後続の最高裁判例を確認せよ。同じソースを何度も検索し直さず、最大2ラウンドで速やかに執筆へ移ること。\n"
                "- 十分な一次資料が揃ったら**関連性・権威（最高裁・現行条文・監督指針・公式Q&A・最新パブコメ）・新しさ**で厳選（3〜8件）して執筆へ移る。\n\n"
                "### ③ レポート執筆（厳格な一次資料根拠・自然な法務文書）\n"
                "- 構成：①結論・要点、②根拠法令・監督指針・公式Q&A・パブコメ・判例の整理（比較表やMermaid図・数式が有効な場面では積極活用）、③実務上の留意点・未確認事項。\n"
                "- 根拠となる一次資料には必ずツール戻り値の `ref`（例: `[S1]`, `[S2]`）または統一URI（`[law:...]` 等）を併記せよ。長い15桁の法令IDを手打ちするとゼロ個数ミスが起きやすいため、**可能な限り短い `[S1]` `[S2]` をそのまま使うこと**（システムが自動で正規URIへ展開する）。複数資料を引く場合は `[S1][S2]` のように個別の参照番号を並べ、`#Q014-15` のような範囲表記を自作しないこと。\n"
                "- **内部用語の禁止**：ユーザー向け回答には「引用ゲート」「関所」「ResearchPacket」「引用ブロック」「ツール呼び出し上限」「了解しました」等のシステム内部の仕組み・ツール名・メタ応答を**絶対に書かないこと**。法務調査レポート本体のみを自然な日本語で出力せよ。\n"
                "- DBが未配置（available=false）または検索していない領域を「該当なし」と断定せず、「未確認・要別途確認」と正直に記載せよ。"
            ),
            inject_gate_errors=True,
        ),
        tools=[
            pub_expand_synonyms,
            pub_fsa_gl_search,
            pub_fsa_qa_search,
            pub_fsa_search,
            pub_reg_news_search,
            pub_hanrei_search,
            pub_hanrei_citations,
            pub_law_resolve,
            pub_law_get_article,
            pub_law_history,
            pub_law_diff,
            web_legal_search,
            web_fetch_page,
            pub_get_text,
            pub_coverage_status,
        ],
        output_key="artifact:final_answer_draft",
        before_model_callback=before_model,
        before_tool_callback=before_tool,
        after_tool_callback=after_tool,
    )

    answer_gate = AnswerCitationGateAgent(
        name="CitationGate1",
        service=service,
        max_iterations=cfg.guards.max_verify_iterations,
        cfg=cfg,
    )

    verify_loop = LoopAgent(
        name="AutonomousResearchAndVerifyLoop",
        sub_agents=[researcher, answer_gate],
        max_iterations=cfg.guards.max_verify_iterations,
    )

    return SequentialAgent(
        name="AutonomousLegalResearchWorkflow",
        description="自律法務リサーチャー（目的推論→並列調査ループ＆リランク→執筆）＋ 非AI関所1",
        sub_agents=[TurnResetAgent(), verify_loop],
    )


# 後方互換エイリアス
build_fast_research_workflow = build_autonomous_research_workflow
