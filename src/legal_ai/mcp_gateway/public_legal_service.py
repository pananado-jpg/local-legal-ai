"""Unified Public Legal Knowledge Service + Deterministic Citation Verification & Hydration Gate."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
import threading
import unicodedata
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.schemas.research import ResearchPacket

from .egov_client import EgovLawClient
from .fsa_gl_adapter import FsaGlAdapter
from .fsa_pc_adapter import FsaPcAdapter
from .fsa_qa_adapter import FsaQaAdapter
from .hanrei_adapter import HanreiAdapter
from .registry import SourceRegistry
from .synonyms import SynonymExpander
from .uri import KNOWN_SCHEMES, format_law_uri, parse_unified_uri

__all__ = [
    "KNOWN_SCHEMES",
    "PublicLegalService",
    "format_law_uri",
    "parse_unified_uri",
]


def _norm_for_match(text: str) -> str:
    """異体字セレクタ・全半角・空白・改行を正規化して部分文字列一致を判定する。"""
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[\ufe00-\ufe0f\u200b-\u200d\ufeff]", "", s)
    s = re.sub(r"\s+", "", s)
    return s


class PublicLegalService:
    """Unified MCP Gateway の公開知識コア＋監査ログ＋SourceRegistry＋関所1（実在検証＆原文自動添付）。"""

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
        self.fsa_gl = FsaGlAdapter(cfg.resolve_path(cfg.paths.fsa_gl_db), synonyms=self.synonyms)
        self.fsa_qa = FsaQaAdapter(cfg.resolve_path(cfg.paths.fsa_qa_db), synonyms=self.synonyms)
        self.audit_db_path = cfg.resolve_path(cfg.paths.audit_db)
        self.audit_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._audit_lock = threading.Lock()
        self._deleted_session_ids: set[str] = set()
        self._init_audit_db()

        self.registry = SourceRegistry()
        self.registry.register("hanrei", self._resolve_hanrei)
        self.registry.register("fsa_pc", self._resolve_fsa_pc)
        self.registry.register("fsa_gl", self._resolve_fsa_gl)
        self.registry.register("fsa_qa", self._resolve_fsa_qa)
        self.registry.register("law", self._resolve_law)

    def _connect_audit(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.audit_db_path, timeout=5.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=5000;")
        return con

    def _init_audit_db(self) -> None:
        with self._audit_lock, self._connect_audit() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS search_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    source TEXT NOT NULL,
                    query TEXT NOT NULL,
                    hits INTEGER NOT NULL,
                    matter_id TEXT,
                    session_id TEXT
                );
                """
            )
            cols = {r[1] for r in con.execute("PRAGMA table_info(search_log)")}
            if "session_id" not in cols:
                con.execute("ALTER TABLE search_log ADD COLUMN session_id TEXT")
                # 移行時: 旧版の session_id=NULL 行の平文クエリは連動削除不能なため伏せる (N-6)
                con.execute("UPDATE search_log SET query = '[redacted-legacy]' WHERE session_id IS NULL")

    def log_search(
        self,
        actor: str,
        source: str,
        query: str,
        hits: int,
        matter_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        with self._audit_lock:
            if session_id and session_id in self._deleted_session_ids:
                return
            with self._connect_audit() as con:
                con.execute(
                    "INSERT INTO search_log(at, actor, source, query, hits, matter_id, session_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        dt.datetime.now(dt.UTC).isoformat(),
                        actor,
                        source,
                        query[:500],
                        int(hits),
                        matter_id,
                        session_id,
                    ),
                )

    def purge_session_audit(self, session_id: str) -> None:
        """N-6: ロック内で削除済み登録＋既存ログ削除を原子的に行い、遅延書き込みによる残存も防ぐ。"""
        with self._audit_lock:
            self._deleted_session_ids.add(session_id)
            with self._connect_audit() as con:
                con.execute("DELETE FROM search_log WHERE session_id = ?", (session_id,))

    def search_fsa_pc(
        self,
        *,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """金融庁パブコメ検索（監査ログ自動記録付き）。"""
        res = self.fsa_pc.search(**kwargs)
        q_desc = " ".join(kwargs.get("keywords") or []) or str(kwargs.get("law_id") or kwargs.get("guideline") or "*")
        self.log_search(
            actor,
            "pub:fsa_pc",
            q_desc,
            int(res.get("total", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def search_hanrei(
        self,
        *,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """判例DB検索（監査ログ自動記録付き）。"""
        res = self.hanrei.search(**kwargs)
        q_desc = " ".join(kwargs.get("keywords") or []) or str(kwargs.get("law_id") or "*")
        self.log_search(
            actor,
            "pub:hanrei",
            q_desc,
            int(res.get("total", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def search_fsa_gl(
        self,
        *,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """金融庁監督指針・ガイドライン検索（監査ログ自動記録付き）。"""
        res = self.fsa_gl.search(**kwargs)
        q_desc = " ".join(kwargs.get("keywords") or []) or str(kwargs.get("doc_slug") or kwargs.get("law_id") or "*")
        self.log_search(
            actor,
            "pub:fsa_gl",
            q_desc,
            int(res.get("total", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def search_fsa_qa(
        self,
        *,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """金融庁公式Q&A/FAQ検索（監査ログ自動記録付き）。"""
        res = self.fsa_qa.search(**kwargs)
        q_desc = " ".join(kwargs.get("keywords") or []) or str(kwargs.get("doc_slug") or kwargs.get("law_id") or "*")
        self.log_search(
            actor,
            "pub:fsa_qa",
            q_desc,
            int(res.get("total", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def _resolve_hanrei(self, parsed: dict[str, Any], context_window: int) -> dict[str, Any]:
        return self.hanrei.get_text(parsed["hanrei_id"], parsed["para_seq"], window=context_window)

    def _resolve_fsa_pc(self, parsed: dict[str, Any], _context_window: int) -> dict[str, Any]:
        return self.fsa_pc.get_text(parsed["qa_id"])

    def _resolve_fsa_gl(self, parsed: dict[str, Any], context_window: int) -> dict[str, Any]:
        return self.fsa_gl.get_text(parsed["section_uid"], context_window=context_window)

    def _resolve_fsa_qa(self, parsed: dict[str, Any], _context_window: int) -> dict[str, Any]:
        return self.fsa_qa.get_text(parsed["qa_uid"])

    def _resolve_law(self, parsed: dict[str, Any], _context_window: int) -> dict[str, Any]:
        # N-2: `-` は条の枝番専用、項は `:pN` のみ。`-N` の項フォールバックは禁止（架空の枝番が別項に誤解決されるのを防ぐ）
        return self.egov.get_article(
            parsed["law_id"],
            article=parsed.get("article"),
            paragraph=parsed.get("paragraph"),
            as_of=parsed.get("as_of"),
        )

    def get_text(self, uri: str, context_window: int = 1) -> dict[str, Any]:
        return self.registry.get_text(uri, context_window=context_window)

    def verify_and_hydrate_citations(self, citations: list[dict[str, Any]]) -> dict[str, Any]:
        """非AI決定論的関所: 各引用URIのDB実在と抜粋一致を検証し、原文全文(full_text)を自動添付する。"""
        results: list[dict[str, Any]] = []
        errors: list[str] = []
        network_errors: list[str] = []

        for item in citations:
            uri = str(item.get("uri") or "").strip()
            excerpt = str(item.get("excerpt") or item.get("quoted_snippet") or "").strip()
            rec = self.get_text(uri)
            if not rec.get("found"):
                err_kind = rec.get("error_kind") or "not_found"
                if err_kind == "network":
                    err = f"検証通信エラー: `{uri}` ({rec.get('error', 'network_error')})"
                    network_errors.append(err)
                    errors.append(err)
                    results.append(
                        {
                            "uri": uri,
                            "exists": None,
                            "error_kind": "network",
                            "snippet_match": "none",
                            "error": err,
                        }
                    )
                else:
                    err = f"URI不実在: `{uri}` ({rec.get('error', 'not_found')})"
                    errors.append(err)
                    results.append(
                        {
                            "uri": uri,
                            "exists": False,
                            "error_kind": err_kind,
                            "snippet_match": "none",
                            "error": err,
                        }
                    )
                continue

            full_text = rec.get("full_text") or ""
            snippet_match = "skipped_empty"
            if excerpt:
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
                    "uri": rec.get("uri", uri),
                    "exists": True,
                    "snippet_match": snippet_match,
                    "as_of": rec.get("as_of"),
                    "page_ref": rec.get("page_ref"),
                    "full_text": full_text,
                }
            )

        return {
            "all_valid": len(errors) == 0,
            "has_network_error": len(network_errors) > 0,
            "network_errors": network_errors,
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

        hydrated_packet = packet.model_copy(
            update={
                "authorities": hydrated_auths,
                "hydrated": True,
                "gate_status": "passed",
            }
        )
        return True, [], hydrated_packet
