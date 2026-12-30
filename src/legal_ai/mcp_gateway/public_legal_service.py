"""Unified Public Legal Knowledge Service + Deterministic Citation Verification & Hydration Gate."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
import unicodedata
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.schemas.research import ResearchPacket

from .egov_client import EgovLawClient
from .fsa_pc_adapter import FsaPcAdapter
from .hanrei_adapter import HanreiAdapter
from .synonyms import SynonymExpander


def _norm_for_match(text: str) -> str:
    """異体字セレクタ・全半角・空白・改行を正規化して部分文字列一致を判定する。"""
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[\ufe00-\ufe0f\u200b-\u200d\ufeff]", "", s)
    s = re.sub(r"\s+", "", s)
    return s


def parse_unified_uri(uri: str) -> dict[str, Any]:
    """統一URI規約（Spec 3）をパースする。
    Examples:
      hanrei:H0000004#24
      fsa_pc:P0000001#Q001
      law:356AC0000000059#12-2
      law:356AC0000000059@2025-01-01#12-2-1
    """
    u = (uri or "").strip()
    if ":" not in u:
        return {"scheme": "invalid", "raw": u}
    scheme, rest = u.split(":", 1)
    if scheme == "hanrei":
        m = re.fullmatch(r"(H\d{7})(?:#(\d+))?", rest)
        if not m:
            return {"scheme": "invalid", "raw": u}
        return {"scheme": "hanrei", "hanrei_id": m.group(1), "para_seq": int(m.group(2)) if m.group(2) else None}
    if scheme == "fsa_pc":
        m = re.fullmatch(r"(P\d{7}#Q\d+)", rest)
        if not m:
            return {"scheme": "invalid", "raw": u}
        return {"scheme": "fsa_pc", "qa_id": m.group(1)}
    if scheme == "law":
        m = re.fullmatch(r"([A-Za-z0-9_]+)(?:@(\d{4}-\d{2}-\d{2}))?(?:#([0-9_の\-]+))?", rest)
        if not m:
            return {"scheme": "invalid", "raw": u}
        art = None
        para = None
        if m.group(3):
            # 12-2 (条の枝番) か 38-1 (項) かは e-Gov 取得時に解決できるようそのまま渡す
            art = m.group(3)
        return {"scheme": "law", "law_id": m.group(1), "as_of": m.group(2), "article": art, "paragraph": para}
    return {"scheme": scheme, "raw": u}


class PublicLegalService:
    """Unified MCP Gateway の公開知識コア＋監査ログ＋関所1（実在検証＆原文自動添付）。"""

    def __init__(self, cfg: RuntimeConfig) -> None:
        self.cfg = cfg
        self.synonyms = SynonymExpander(cfg.resolve_path(cfg.paths.synonyms_yaml))
        self.egov = EgovLawClient(
            law_master_json=cfg.resolve_path(cfg.paths.law_master_json),
            cache_db_path=cfg.resolve_path(cfg.paths.egov_cache_db),
            base_url=cfg.egov.base_url,
            cache_ttl_days=cfg.egov.cache_ttl_days,
            timeout_sec=cfg.egov.timeout_sec,
            allow_network=cfg.egov.allow_network,
        )
        self.hanrei = HanreiAdapter(cfg.resolve_path(cfg.paths.hanrei_db))
        self.fsa_pc = FsaPcAdapter(cfg.resolve_path(cfg.paths.fsa_pc_db), synonyms=self.synonyms)
        self.audit_db_path = cfg.resolve_path(cfg.paths.audit_db)
        self.audit_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_audit_db()

    def _init_audit_db(self) -> None:
        with sqlite3.connect(self.audit_db_path) as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS search_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    source TEXT NOT NULL,
                    query TEXT NOT NULL,
                    hits INTEGER NOT NULL,
                    matter_id TEXT
                );
                """
            )

    def log_search(self, actor: str, source: str, query: str, hits: int, matter_id: str | None = None) -> None:
        with sqlite3.connect(self.audit_db_path) as con:
            con.execute(
                "INSERT INTO search_log(at, actor, source, query, hits, matter_id) VALUES (?, ?, ?, ?, ?, ?)",
                (dt.datetime.now(dt.timezone.utc).isoformat(), actor, source, query[:500], hits, matter_id),
            )

    def get_text(self, uri: str, context_window: int = 1) -> dict[str, Any]:
        parsed = parse_unified_uri(uri)
        scheme = parsed["scheme"]
        if scheme == "hanrei":
            return self.hanrei.get_text(parsed["hanrei_id"], parsed["para_seq"], window=context_window)
        if scheme == "fsa_pc":
            return self.fsa_pc.get_text(parsed["qa_id"])
        if scheme == "law":
            # まず条番号全体で試み、見つからなければ末尾を項番号としてフォールバック
            art = parsed["article"]
            res = self.egov.get_article(parsed["law_id"], article=art, as_of=parsed["as_of"])
            if not res.get("found") and art and "-" in art:
                head, tail = art.rsplit("-", 1)
                res2 = self.egov.get_article(parsed["law_id"], article=head, paragraph=tail, as_of=parsed["as_of"])
                if res2.get("found"):
                    return res2
            return res
        return {"found": False, "error": f"unsupported_or_invalid_uri: {uri}"}

    def verify_and_hydrate_citations(self, citations: list[dict[str, Any]]) -> dict[str, Any]:
        """非AI決定論的関所: 各引用URIのDB実在と抜粋一致を検証し、原文全文(full_text)を自動添付する。"""
        results: list[dict[str, Any]] = []
        errors: list[str] = []

        for item in citations:
            uri = str(item.get("uri") or "").strip()
            excerpt = str(item.get("excerpt") or item.get("quoted_snippet") or "").strip()
            rec = self.get_text(uri)
            if not rec.get("found"):
                err = f"URI不実在: `{uri}` ({rec.get('error', 'not_found')})"
                errors.append(err)
                results.append({"uri": uri, "exists": False, "snippet_match": "none", "error": err})
                continue

            full_text = rec.get("full_text") or ""
            snippet_match = "skipped_empty"
            if excerpt:
                # 抜粋が長すぎる・先頭末尾に「…」がある場合はトリムして照合
                clean_ex = excerpt.strip("…・.「」『』\"' ")
                if _norm_for_match(clean_ex) in _norm_for_match(full_text):
                    snippet_match = "exact_norm"
                else:
                    snippet_match = "mismatch"
                    errors.append(
                        f"抜粋不一致: `{uri}` の excerpt が DB原文と一致しません。要約・言い換えをせず原文から正確に抜き出してください。"
                    )

            results.append(
                {
                    "uri": uri,
                    "exists": True,
                    "snippet_match": snippet_match,
                    "as_of": rec.get("as_of"),
                    "page_ref": rec.get("page_ref"),
                    "full_text": full_text,
                }
            )

        return {
            "all_valid": len(errors) == 0,
            "errors": errors,
            "results": results,
        }

    def verify_and_hydrate_packet(self, packet: ResearchPacket) -> tuple[bool, list[str], ResearchPacket]:
        """関所1（ResearchPacket 専用）: 検証＋原文全文(full_text)の無改変自動添付を実行する。"""
        errors: list[str] = []
        if not packet.search_trace:
            errors.append("search_trace が空です。検索したソース・クエリ・収録範囲を必ず記録してください。")

        check = self.verify_and_hydrate_citations([{"uri": a.uri, "excerpt": a.excerpt} for a in packet.authorities])
        errors.extend(check["errors"])

        if errors:
            return False, errors, packet

        # 全件OK: DBから取得した本物の原文全文（full_text）とメタ情報を Python で自動添付（ハイドレート）
        hydrated_auths = []
        for auth, res in zip(packet.authorities, check["results"]):
            hydrated_auths.append(
                auth.model_copy(
                    update={
                        "full_text": res["full_text"],
                        "as_of": auth.as_of or res.get("as_of"),
                        "page_ref": auth.page_ref or res.get("page_ref"),
                    }
                )
            )

        hydrated_packet = packet.model_copy(update={"authorities": hydrated_auths, "hydrated": True})
        return True, [], hydrated_packet
