"""Single-shot structured statute reference extractor (unstructured Japanese prose -> JSON).

Used ONLY as the extraction step in Neuro-Symbolic citation verification:
- LLM reads Japanese context (headings, tables, trailing law names like '125条は府令の条文です',
  omitted law names, pronouns like '同法'/'府令') and outputs structured `{law_name, article}` JSON.
- Verification (e-Gov master lookup + fetched-source matching + pass/fail decision) remains 100% deterministic.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.harness.model_factory import probe_local_openai_model

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "あなたは日本語法務文書から「言及されている法令名と条番号」を機械的に構造化抽出する専用エクストラクタである。\n"
    "以下の厳格なルールに従い、JSONオブジェクト1個のみを出力せよ（前置き・解説・合否判定・Markdown装飾は禁止）：\n"
    '{"mentions": [{"span": "本文中の表記", "law_name": "正式法令名（文脈から特定不能ならnull）", "article": "条番号（例: 43-2, 43-2-2, 125）"}]}\n\n'
    "ルール：\n"
    "1. 本文中で言及されたすべての条文（省略表記『43条の2』、後置表記『125条・132条は金融商品取引業等に関する内閣府令の条文です』、表内、見出しまたぎ、『同法』『府令』等）を文脈から正確に帰属させて漏れなく抽出せよ。\n"
    "2. 複数条文の並列（例:『125条・132条』『43条の2の2・43条の3』）は必ず1条ずつ別要素に展開せよ。\n"
    "3. 『条番号』は算用数字とハイフンで正規化せよ（例:『第四十三条の二の二』→『43-2-2』、『125条』→『125』）。項番号（第2項等）は含めない。\n"
    "4. 既存の法令名略称（金商法→金融商品取引法、金商業等府令→金融商品取引業等に関する内閣府令 等）は可能な限り正式名称で出力せよ。\n"
    "5. 『3条分』『全5条』のような件数表現や条文以外の数字は抽出しないこと。\n"
    "6. 同一の (law_name, article) ペアが本文中に複数回登場する場合は重複出力せず1件にまとめよ（JSONを簡潔に保つこと）。"
)


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        return None
    return None


def extract_statute_mentions_via_local_llm(
    cfg: RuntimeConfig,
    answer_text: str,
    candidate_law_titles: list[str] | None = None,
    *,
    timeout_sec: float = 25.0,
) -> list[dict[str, Any]] | None:
    """Call local OpenAI-compatible LLM (non-thinking fast JSON mode) to extract statute mentions.
    Returns list of `{span, law_name, article}` dicts, or `None` if unavailable/failed so caller falls back safely.
    """
    if cfg.llm.provider != "openai" or not cfg.llm.api_base:
        return None

    probed = probe_local_openai_model(cfg.llm.api_base, timeout_sec=1.2)
    if not probed.get("online"):
        return None
    model_id = str(probed.get("model_id") or cfg.llm.model).removeprefix("openai/")

    cand_block = ""
    if candidate_law_titles:
        uniq = list(dict.fromkeys(t for t in candidate_law_titles if t))[:12]
        cand_block = (
            "参考（この調査で参照した法令正式名称候補）：\n"
            + "\n".join(f"- {t}" for t in uniq)
            + "\n\n"
        )
    user_prompt = (
        f"{cand_block}以下の本文から言及されているすべての法令・条文をJSONで抽出せよ：\n\n"
        f"{answer_text[:16000]}"
    )

    prefix = '{"mentions": ['
    prefill_payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": 1500,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": prefix},
        ],
        # Assistant prefill skips verbose reasoning loops on reasoning-capable vLLM servers (e.g. nemochonk-nano)
        # and returns pure JSON in ~2-4 seconds.
        "continue_final_message": True,
        "add_generation_prompt": False,
    }
    plain_payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": 2000,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    url = cfg.llm.api_base.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.llm.api_key:
        headers["Authorization"] = f"Bearer {cfg.llm.api_key}"

    def _post(body_dict: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body_dict, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    used_prefill = True
    try:
        raw_body = _post(prefill_payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            used_prefill = False
            try:
                raw_body = _post(plain_payload)
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                OSError,
            ) as exc2:
                logger.debug("Structured statute extractor fallback failed: %s", exc2)
                return None
        else:
            logger.debug("Structured statute extractor HTTP %s: %s", exc.code, exc)
            return None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.debug("Structured statute extractor unavailable: %s", exc)
        return None

    choices = raw_body.get("choices") or []
    if not choices:
        return None
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    if used_prefill and content and not content.startswith('{"mentions"'):
        content = prefix + content
    parsed = _extract_json_dict(content)
    if not parsed or not isinstance(parsed.get("mentions"), list):
        return None

    out: list[dict[str, Any]] = []
    for item in parsed["mentions"]:
        if not isinstance(item, dict):
            continue
        art = str(item.get("article") or "").strip()
        if not art:
            continue
        law_name = item.get("law_name")
        out.append(
            {
                "span": str(item.get("span") or "").strip(),
                "law_name": str(law_name).strip() if law_name else None,
                "article": art,
            }
        )
    return out
