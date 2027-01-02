"""Shared deterministic legal citation scanner, normalizer, and handle expander.

Used by both Research (`AnswerCitationGateAgent`) and Writing (`verify_draft_citations`)
so statute/court-case/handle verification logic lives in a single dependency-free module.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from typing import Any

from pydantic import ValidationError

from legal_ai.mcp_gateway.egov_client import normalize_article_key
from legal_ai.mcp_gateway.public_legal_service import PublicLegalService
from legal_ai.mcp_gateway.uri import parse_unified_uri
from legal_ai.schemas.research import AuthorityItem, ResearchPacket, SearchTraceItem

# C-1 & R2-1..R2-4 & R3: NFKC正規化＋空白/装飾/法令番号括弧除去後の厳格検査パターン
# R3-#1: (?:法律|法)(?:施行規則|施行令|施行細則)? を貪欲結合し、「銀行法施行規則」が「銀行法」に誤帰属する事故を防止
_LAW_SUFFIX_PAT = (
    r"(?:(?:法律|法)(?:施行規則|施行令|施行細則)?|施行規則|施行令|施行細則|内閣府令|府令|省令|政令|規則|条例|憲法|令)"
)
_ART_COUNTER_PAT = r"年|月|日(?!本)|%|％|割(?!当)|倍|円|名(?!義)|人|社(?!債)|件|個(?!別|人)|回|項|号|分(?!割|配|離)|週|時(?!点)|頁|つ|[かヶ箇](?:月|国|所|年|条)"
_ART_NUM_PAT = (
    r"([0-9〇○一二三四五六七八九十百千]+(?:の[0-9〇○一二三四五六七八九十百千]+)*)条"
    rf"((?:の[0-9〇○一二三四五六七八九十百千]+(?![0-9〇○一二三四五六七八九十百千]|{_ART_COUNTER_PAT}))*)"
)
_STATUTE_ARTICLE_RE = re.compile(
    rf"([\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]{{1,28}}?{_LAW_SUFFIX_PAT})第?{_ART_NUM_PAT}"
)
# R3-#2 & R4 & R7-L1: 「第」付きや法令名直後の「条文/条項」は捕捉し、単独の「3条件」「5条項」「条約」「1条目(※『目的』除外せず)」のみ除外
_ANY_ARTICLE_RE = re.compile(rf"(?:第{_ART_NUM_PAT}|{_ART_NUM_PAT}(?![件項文別種約]|目(?!的)))")
_ARTICLE_SCAN_RE = re.compile(rf"(第)?{_ART_NUM_PAT}")
_NON_STATUTE_AFTER_ART_RE = re.compile(r"^(?:[件項文別種約]|目(?!的))")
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
_SUB_RULE_PRONOUNS = frozenset(
    {
        "同内閣府令",
        "本内閣府令",
        "当該内閣府令",
        "内閣府令",
        "同府令",
        "本府令",
        "当該府令",
        "府令",
        "同省令",
        "本省令",
        "当該省令",
        "省令",
        "同施行規則",
        "本施行規則",
        "当該施行規則",
        "同規則",
        "本規則",
        "当該規則",
        "規則",
    }
)
_SUB_ORDER_PRONOUNS = frozenset(
    {
        "同施行令",
        "本施行令",
        "当該施行令",
        "同政令",
        "本政令",
        "当該政令",
    }
)
# R10-M2: 「同令」「本令」「当該令」「令」 refer to the most recently mentioned subordinate order OR ordinance
_GENERIC_ORDER_PRONOUNS = frozenset({"同令", "本令", "当該令", "令"})
_LAW_PRONOUNS = (
    frozenset({"同法", "本法", "当該法", "法"}) | _SUB_ORDER_PRONOUNS | _GENERIC_ORDER_PRONOUNS | _SUB_RULE_PRONOUNS
)
# R10-M1: Dynamically generate pronoun regex from the exact pronoun set (longest-first) so sets & regex never drift
_PRONOUN_ALT = "|".join(re.escape(p) for p in sorted(_LAW_PRONOUNS, key=len, reverse=True))
_PRONOUN_END_RE = re.compile(rf"(?:^|[、。・「」『』（）\(\)\[\]\|/,:;\sぁ-ん]|及び|並びに|又は)({_PRONOUN_ALT})$")
_SUBORDINATE_PRONOUN_RE = re.compile(r"(同法|本法|当該法)(施行規則|施行令|施行細則)$")
# R10-H5: Internal/contract document references (used for contract Reviewer & corporate rules)
_INTERNAL_DOC_PATTERN = (
    r"(?:(?:本|当|原|当該)?[\u4e00-\u9fffァ-ヶー]{0,12}"
    r"(?:契約書?|覚書|合意書|規約|約款|定款|内規|就業規則|"
    r"(?:社内|管理|業務|取締役会|監査役会|委員会|服務|倫理|報酬|給与|賃金|育児|介護|旅費|情報セキュリティ|個人情報保護)(?:規則|規程))"
    r"|契約|規約|約款|定款|規程|内規|指針|要領|基準|条約|協定|合意書|覚書|ガイドライン|マニュアル)"
)
_INTERNAL_DOC_END_RE = re.compile(rf"(?:^|[、。・「」『』（）\(\)\[\]\|/,:;\sぁ-ん])({_INTERNAL_DOC_PATTERN})$")
_INTERNAL_DOC_SPAN_RE = re.compile(rf"(?:^|[、。・「」『』（）\(\)\[\]\|/,:;\sぁ-ん])({_INTERNAL_DOC_PATTERN})")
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
    "就業規則",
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
    r"(?:[、。・「」『』（）\(\)\[\]\|/,:;\sぁ-ん]|本件|当該|改正前|改正後|改正|現行|旧|新)$"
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
    # R9-H4: Preserve a separator between branch articles and following captions ("第327条の2 社外取締役" -> "第327条の2、社外取締役") before stripping spaces
    s = re.sub(r"(条(?:の[0-9〇○一二三四五六七八九十百千]+)+)[ \t\u3000]+(?=[^\sの0-9])", r"\1、", s)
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


_GENERIC_STATUTE_CLASS_NOUNS = frozenset(
    {
        "",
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
        "法",
        "令",
        "旧法",
        "新法",
        "改正法",
        "現行法",
        "関係法令",
        "関連法令",
    }
)


def _strip_statute_clause_modifiers(raw_label: str) -> str:
    """Strip leading hiragana grammatical fragments and generic temporal modifiers (現行/改正/旧/新)."""
    s = re.sub(
        r"^(?:現行|改正前|改正後|改正|本件|当該|旧|新|および|及び|並びに)+",
        "",
        (raw_label or "").strip(),
    )
    return re.sub(r"^[ぁ-ん]+", "", s).strip()


_MINISTRY_ORD_PREFIX = r"(?:法?務|総務|財務|文部科学|厚生労働|農林水産|経済産業|国土交通|環境|防衛|主務|外務)"
# R9-H3: Require a grammatical boundary (start or hiragana particle like その他の/所定の/に) before generic delegation nouns so fabricated laws like 架空金融統制政令 / ドイツ政令 / 架空金融関係規則 are NEVER exempted
_DELEGATION_PHRASE_RE = re.compile(
    rf"(?:^|[ぁ-ん])(?:(?:関係|該当|当該)?(?:政令|内閣府令|府令|省令|規則|命令)|{_MINISTRY_ORD_PREFIX}省令|(?:公正取引|国家公安|個人情報保護)委員会規則)$|^年法律$"
)


def _extract_law_mentions_in_span(
    service: PublicLegalService, span_text: str
) -> list[tuple[int, dict[str, Any] | None, str]]:
    """テキスト区間内の法令名言及（解決済み／未解決の架空法令／社内規程・契約書含む）を出現位置順で抽出する。

    R10-H4: まず法令名簿の最長一致（`find_law_mentions_in_text`）で長大な正式名称・読点入り法令名を網羅解決し、
    未解決区間のみ正規表現で架空法令名（例: 架空金融統制法）や内部文書参照を補完抽出する。
    """
    found: list[tuple[int, dict[str, Any] | None, str]] = []
    dict_spans: list[tuple[int, int]] = []
    if hasattr(service.egov, "find_law_mentions_in_text"):
        for s_pos, e_pos, res, _key in service.egov.find_law_mentions_in_text(span_text, _BOUNDARY_PREFIX_END_RE):
            dict_spans.append((s_pos, e_pos))
            found.append((e_pos, res, str(res.get("title") or _key)))

    for m in _LAW_NAME_CAND_RE.finditer(span_text):
        # Skip spans already covered by an exact dictionary match
        if any(ds <= m.start() < de or ds < m.end() <= de for ds, de in dict_spans):
            continue
        raw = m.group(1)
        if raw.endswith(_NON_STATUTE_SUFFIXES) or raw in _LAW_PRONOUNS:
            continue
        res = _resolve_law_name_boundary_safe(service, raw)
        if res:
            found.append((m.end(), res, str(res.get("title") or raw)))
        else:
            # 境界分割した末尾の候補語が未登録法令名（例: 架空金融統制法 / デジタル資産管理法施行規則 / ドイツ民法）か判定
            parts = re.split(r"[はがをにでとやもへ、。・「」『』（）\(\)\[\]\|/,:;\s]", raw)
            cand = _strip_statute_clause_modifiers(parts[-1] if parts else raw)
            is_delegation = bool(_DELEGATION_PHRASE_RE.search(cand))
            is_internal_doc = bool(_INTERNAL_DOC_END_RE.search(cand))
            if (
                cand
                and len(cand) >= 3
                and not is_delegation
                and not is_internal_doc
                and cand not in _LAW_PRONOUNS
                and not _SUBORDINATE_PRONOUN_RE.search(cand)
                and not cand.endswith(_NON_STATUTE_SUFFIXES)
                and not any(cand.endswith(w) for w in _NON_STATUTE_DOC_WORDS)
                and cand not in _GENERIC_STATUTE_CLASS_NOUNS
            ):
                found.append((m.end(), None, cand))
    found.sort(key=lambda item: item[0])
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
    """テキスト中の全条文言及を走査し、直接隣接（attribution='direct'）と文脈依存（attribution='context'）を分離して返す。

    R10-H4: 法令名簿の最長一致を正規表現より優先し、28字超・読点入りの正式法令名を100%解決する。
    R10-H5: 契約書・社内規程等の内部文書文脈（`internal_document`）を追跡し、後続の裸条番号が法律へ誤帰属するのを防ぐ。
    R10-M2: 「同令」「本令」は直近の命令（政令・府省令のいずれか新しい方）へ帰属させる。
    """
    norm = _normalize_for_legal_scan(text)
    results: list[dict[str, Any]] = []
    last_parent_law: dict[str, Any] | None = None
    last_sub_order: dict[str, Any] | None = None
    last_sub_rule: dict[str, Any] | None = None
    last_sub_any_order: dict[str, Any] | None = None
    last_cited_law: dict[str, Any] | None = None
    last_unresolved_name: str | None = None
    last_context_kind: str = "statute"  # "statute" | "internal_document"
    cursor = 0

    def _record_resolved_law(lres: dict[str, Any]) -> None:
        nonlocal last_parent_law, last_sub_order, last_sub_rule, last_sub_any_order
        nonlocal last_cited_law, last_unresolved_name, last_context_kind
        t = str(lres.get("title") or "")
        last_cited_law = lres
        last_unresolved_name = None
        last_context_kind = "statute"
        if t.endswith(("施行規則", "内閣府令", "府令", "省令", "規則", "施行細則")):
            last_sub_rule = lres
            last_sub_any_order = lres
        elif t.endswith(("施行令", "政令")):
            last_sub_order = lres
            last_sub_any_order = lres
        else:
            last_parent_law = lres

    for m in _ARTICLE_SCAN_RE.finditer(norm):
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

        # Markdown見出しをまたいだ場合、直前セクション末尾の下位法令・内部文書引きずりをリセット
        if re.search(r"(?:^|\n)#{1,4}", between):
            last_cited_law = last_parent_law
            last_unresolved_name = None
            last_context_kind = "statute"

        pre_window = norm[max(0, m.start() - 120) : m.start()]
        if not has_dai and _NON_STATUTE_COUNT_PREFIX_RE.search(pre_window):
            continue
        pre_stripped = re.sub(r"\(以下[「『][^」』]{1,8}[」』]という。?\)$", "", pre_window)
        pre_stripped = re.sub(r"[「」『』（）\(\)\|｜\sの]+$", "", pre_stripped)

        # 区間内に登場した法令名・内部文書名で種別ごとに追跡更新
        span_laws = _extract_law_mentions_in_span(service, between)
        last_law_end_in_between = -1
        for end_pos, lres, lname in span_laws:
            last_law_end_in_between = end_pos
            if lres is not None:
                _record_resolved_law(lres)
            else:
                last_cited_law = None
                last_unresolved_name = lname
                last_context_kind = "statute"
                if lname.endswith(("施行規則", "内閣府令", "府令", "省令", "規則", "施行細則")):
                    last_sub_rule = None
                elif lname.endswith(("施行令", "政令")):
                    last_sub_order = None
                else:
                    last_parent_law = None

        # R10-H5: If an internal/contract document appeared in `between` AFTER the last statute mention,
        # switch active context to `internal_document` so following bare articles stay internal.
        for doc_m in _INTERNAL_DOC_SPAN_RE.finditer(between):
            if doc_m.end() > last_law_end_in_between:
                # Don't override if that span was actually a real law
                matched_real = (
                    service.egov.match_law_name_suffix(between[: doc_m.end()], _BOUNDARY_PREFIX_END_RE)
                    if hasattr(service.egov, "match_law_name_suffix")
                    else None
                )
                if matched_real is None:
                    last_context_kind = "internal_document"
                    last_cited_law = None
                    last_unresolved_name = None

        # R10-H4: First check exact dictionary longest-match right before the article (handles >28-char & comma titles!)
        dict_direct = (
            service.egov.match_law_name_suffix(pre_stripped, _BOUNDARY_PREFIX_END_RE)
            if hasattr(service.egov, "match_law_name_suffix")
            else None
        )
        if dict_direct is not None:
            d_res, d_key = dict_direct
            _record_resolved_law(d_res)
            results.append(
                {
                    "status": "resolved",
                    "attribution": "direct",
                    "law_id": str(d_res["law_id"]),
                    "law_title": str(d_res.get("title") or d_key),
                    "art_norm": art_norm,
                    "art_disp": art_disp,
                    "raw_span": f"{d_key}{art_disp}",
                }
            )
            continue

        # R10-H5: Direct internal/contract document reference right before the article (e.g., 本契約第5条, 就業規則第20条, 取締役会規則第3条)
        if _INTERNAL_DOC_END_RE.search(pre_stripped) or any(pre_stripped.endswith(w) for w in _NON_STATUTE_DOC_WORDS):
            last_context_kind = "internal_document"
            last_cited_law = None
            last_unresolved_name = None
            continue

        # R7-L1: 「3条件」「5条項」等の非条文名詞は「第」も直前法令名もない場合のみ除外
        if (
            not has_dai
            and _NON_STATUTE_AFTER_ART_RE.match(norm[m.end() : m.end() + 2])
            and not _DIRECT_LAW_END_RE.search(pre_stripped)
        ):
            continue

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
                last_context_kind = "statute"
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

        # R4-A & R10-M1: 集合から動的生成した正規表現で代名詞・単独略称を漏れなく捕捉
        pronoun_m = _PRONOUN_END_RE.search(pre_stripped)
        pronoun_hit = pronoun_m.group(1) if pronoun_m else None

        # 末尾固定($)で直前語に密着する未登録法令名候補を判定 -> attribution='direct'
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
                parts = re.split(
                    r"[はがをにでとやもへ、。・「」『』（）\(\)\[\]\|/,:;\s]",
                    raw_pref,
                )
                unres_label = _strip_statute_clause_modifiers(parts[-1] if parts else raw_pref)
                if unres_label in _GENERIC_STATUTE_CLASS_NOUNS:
                    # 「改正する政令第7条」「現行の施行令第7条」等は架空法令名ではなく文脈依存の一般語として扱う
                    if unres_label in ("政令", "施行令"):
                        pronoun_hit = "同政令"
                    elif unres_label == "令":
                        pronoun_hit = "令"
                    elif unres_label in (
                        "内閣府令",
                        "府令",
                        "省令",
                        "施行規則",
                        "規則",
                    ):
                        pronoun_hit = "規則"
                    else:
                        pronoun_hit = "法"
                else:
                    last_cited_law = None
                    last_unresolved_name = unres_label
                    last_context_kind = "statute"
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
            if pronoun_hit in _SUB_RULE_PRONOUNS:
                target_law = last_sub_rule
            elif pronoun_hit in _SUB_ORDER_PRONOUNS:
                target_law = last_sub_order
            elif pronoun_hit in _GENERIC_ORDER_PRONOUNS:
                # R10-M2: 「同令」「本令」は直近の命令（政令・府省令のいずれか新しい方）に帰属
                target_law = last_sub_any_order
            else:
                target_law = last_parent_law
            if target_law is not None:
                last_cited_law = target_law
                last_context_kind = "statute"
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
        post_window = norm[m.end() : min(len(norm), m.end() + 120)]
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

        # R10-H5: 契約書・社内規程の文脈中に続く裸の条番号（例: 本契約第5条および第6条）は内部文書条項として扱う
        if last_context_kind == "internal_document":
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

        # 一次資料本文内の明示的な条文言及（attribution='direct'）のみ資料単位で抽出 (R7-H3)
        for item in _scan_statute_article_citations(service, str(a.get("full_text") or "")):
            if item["status"] == "resolved" and item["law_id"] and item.get("attribution") == "direct":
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


def _coerce_authority_items(items: list[dict[str, Any]] | None) -> list[AuthorityItem]:
    out: list[AuthorityItem] = []
    for a in items or []:
        if isinstance(a, AuthorityItem):
            out.append(a)
        elif isinstance(a, dict):
            st = str(
                a.get("source_type")
                or (str(a.get("uri") or "").split(":", 1)[0] if ":" in str(a.get("uri") or "") else "law")
            )
            default_rel = "Web参考情報（外部サイト・一次資料外）" if st == "web" else "実DBで実在確認・原文添付済"
            try:
                out.append(
                    AuthorityItem(
                        uri=str(a.get("uri") or ""),
                        source_type=st,
                        title=str(a.get("title") or a.get("uri") or ""),
                        as_of=a.get("as_of"),
                        law_revision_id=a.get("law_revision_id"),
                        page_ref=a.get("page_ref"),
                        excerpt=str(a.get("excerpt") or ""),
                        relevance=str(a.get("relevance") or default_rel),
                        full_text=a.get("full_text"),
                    )
                )
            except ValidationError:
                pass
    return out


def _build_packet_dict(
    *,
    query_summary: str,
    gate_status: str,
    traces: list[dict[str, Any]],
    authorities: list[dict[str, Any]],
    supplementary_authorities: list[dict[str, Any]] | None = None,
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
    auth_models = _coerce_authority_items(authorities)
    supp_models = _coerce_authority_items(supplementary_authorities)
    pkt = ResearchPacket(
        packet_id=f"PKT-{uuid.uuid4().hex[:8]}",
        query_summary=query_summary[:300],
        gate_status=gate_status,
        search_trace=trace_models,
        authorities=auth_models,
        supplementary_authorities=supp_models,
        missing_or_uncertain=missing_or_uncertain,
        hydrated=hydrated,
    )
    return pkt.model_dump()
