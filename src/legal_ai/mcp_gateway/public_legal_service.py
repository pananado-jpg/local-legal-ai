"""Unified Public Legal Knowledge Service + Deterministic Citation Verification & Hydration Gate."""

from __future__ import annotations

import contextlib
import datetime as dt
import re
import sqlite3
import threading
import unicodedata
from collections.abc import Iterator
from typing import Any

from legal_ai.config import RuntimeConfig
from legal_ai.schemas.research import ResearchPacket

from .egov_client import EgovLawClient
from .fsa_gl_adapter import FsaGlAdapter
from .fsa_pc_adapter import FsaPcAdapter
from .fsa_qa_adapter import FsaQaAdapter
from .hanrei_adapter import HanreiAdapter
from .query_utils import normalize_keywords, sanitize_text_input
from .reg_news_adapter import RegNewsAdapter
from .registry import SourceRegistry
from .synonyms import SynonymExpander
from .uri import KNOWN_SCHEMES, format_law_uri, parse_unified_uri
from .web_search_client import WebSearchClient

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
        self.reg_news = RegNewsAdapter(cfg.resolve_path(cfg.paths.reg_news_db), synonyms=self.synonyms)
        self.web_search = WebSearchClient(
            cfg.resolve_path(cfg.paths.web_cache_db),
            enabled=cfg.web_search.enabled,
            provider=cfg.web_search.provider,
            searxng_url=cfg.web_search.searxng_url,
            timeout_sec=cfg.web_search.timeout_sec,
            max_results=cfg.web_search.max_results,
            allow_page_fetch=cfg.web_search.allow_page_fetch,
        )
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
        self.registry.register("reg_news", self._resolve_reg_news)
        self.registry.register("web", self._resolve_web)
        self.registry.register("law", self._resolve_law)

    @contextlib.contextmanager
    def _connect_audit(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.audit_db_path, timeout=5.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA secure_delete=ON;")
        con.execute("PRAGMA busy_timeout=5000;")
        try:
            yield con
            con.commit()
        finally:
            con.close()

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
            safe_query = sanitize_text_input(query)[:500]
            with self._connect_audit() as con:
                con.execute(
                    "INSERT INTO search_log(at, actor, source, query, hits, matter_id, session_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        dt.datetime.now(dt.UTC).isoformat(),
                        sanitize_text_input(actor),
                        sanitize_text_input(source),
                        safe_query,
                        int(hits),
                        sanitize_text_input(matter_id) if matter_id else None,
                        sanitize_text_input(session_id) if session_id else None,
                    ),
                )

    def purge_session_audit(self, session_id: str) -> None:
        """N-6 & M-1: ロック内で削除済み登録＋既存ログ削除＋WAL切り詰めを原子的に行い平文残存も防ぐ。"""
        with self._audit_lock:
            self._deleted_session_ids.add(session_id)
            with self._connect_audit() as con:
                con.execute("DELETE FROM search_log WHERE session_id = ?", (session_id,))
                con.commit()
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")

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
        q_desc = " ".join(normalize_keywords(kwargs.get("keywords"))) or sanitize_text_input(
            kwargs.get("law_id") or kwargs.get("guideline") or "*"
        )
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
        q_desc = " ".join(normalize_keywords(kwargs.get("keywords"))) or sanitize_text_input(
            kwargs.get("law_id") or "*"
        )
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
        q_desc = " ".join(normalize_keywords(kwargs.get("keywords"))) or sanitize_text_input(
            kwargs.get("doc_slug") or kwargs.get("law_id") or "*"
        )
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
        q_desc = " ".join(normalize_keywords(kwargs.get("keywords"))) or sanitize_text_input(
            kwargs.get("doc_slug") or kwargs.get("law_id") or "*"
        )
        self.log_search(
            actor,
            "pub:fsa_qa",
            q_desc,
            int(res.get("total", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def search_reg_news(
        self,
        *,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """金融規制・当局・自主規制機関26サイト新着アーカイブDB検索（監査ログ自動記録付き）。"""
        res = self.reg_news.search(**kwargs)
        q_desc = " ".join(normalize_keywords(kwargs.get("keywords"))) or sanitize_text_input(
            kwargs.get("site_id") or kwargs.get("site_group") or "*"
        )
        self.log_search(
            actor,
            "pub:reg_news",
            q_desc,
            int(res.get("total", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def search_web(
        self,
        safe_query: str,
        *,
        limit: int | None = None,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """抽象化済みクエリによるWeb検索（SearXNG＋監査ログ自動記録付き）。"""
        res = self.web_search.search(safe_query, limit=limit)
        self.log_search(
            actor,
            f"web:{self.web_search.provider}",
            sanitize_text_input(safe_query),
            int(res.get("shown", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def fetch_web_page(
        self,
        web_id_or_uri: str,
        *,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Web検索で取得済みの `web:W...` 記事本文をSSRF防御付きで取得・キャッシュする。"""
        res = self.web_search.fetch_page(web_id_or_uri)
        self.log_search(
            actor,
            "web:fetch_page",
            sanitize_text_input(web_id_or_uri),
            1 if res.get("found") else 0,
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def get_law_history(
        self,
        law_id: str,
        *,
        limit: int = 15,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """e-Gov 法令改正履歴取得（監査ログ自動記録付き）。"""
        res = self.egov.get_law_history(law_id, limit=limit)
        self.log_search(
            actor,
            "pub:law_history",
            sanitize_text_input(law_id),
            int(res.get("total_revisions", 0)),
            matter_id=matter_id,
            session_id=session_id,
        )
        return res

    def diff_law_article(
        self,
        law_id: str,
        article: str,
        *,
        before_as_of: str | None = None,
        after_as_of: str | None = None,
        before_revision_id: str | None = None,
        after_revision_id: str | None = None,
        include_unenforced: bool = False,
        actor: str = "service",
        matter_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """e-Gov 条文の新旧対照差分取得（監査ログ自動記録付き）。"""
        res = self.egov.diff_article(
            law_id,
            article,
            before_as_of=before_as_of,
            after_as_of=after_as_of,
            before_revision_id=before_revision_id,
            after_revision_id=after_revision_id,
            include_unenforced=include_unenforced,
        )
        q_desc = f"{law_id}#{article}"
        if before_as_of or after_as_of:
            q_desc += f" ({before_as_of or 'auto'}->{after_as_of or 'current'})"
        self.log_search(
            actor,
            "pub:law_diff",
            sanitize_text_input(q_desc),
            1 if res.get("found") else 0,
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

    def _resolve_reg_news(self, parsed: dict[str, Any], _context_window: int) -> dict[str, Any]:
        return self.reg_news.get_text(parsed["item_uid"])

    def _resolve_web(self, parsed: dict[str, Any], _context_window: int) -> dict[str, Any]:
        return self.web_search.get_text(parsed["web_id"])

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

    def verify_and_hydrate_citations(
        self,
        citations: list[dict[str, Any]],
        *,
        require_excerpt: bool = False,
        seen_uris: set[str] | None = None,
    ) -> dict[str, Any]:
        """非AI決定論的関所: 各引用URIの取得実績・DB実在と抜粋一致を検証し、原文全文(full_text)を自動添付する。"""
        results: list[dict[str, Any]] = []
        errors: list[str] = []
        network_errors: list[str] = []

        for item in citations:
            uri = str(item.get("uri") or "").strip()
            excerpt = str(item.get("excerpt") or item.get("quoted_snippet") or "").strip()
            if seen_uris is not None and uri not in seen_uris:
                err = f"未取得URI引用: `{uri}` は本ターンの検索・精読で取得されていません。"
                errors.append(err)
                results.append(
                    {
                        "uri": uri,
                        "exists": False,
                        "error_kind": "unseen_uri",
                        "snippet_match": "none",
                        "error": err,
                    }
                )
                continue
            rec = self.get_text(uri)
            if not rec.get("found"):
                err_kind = rec.get("error_kind") or "not_found"
                if err_kind in ("network", "offline", "db_unavailable"):
                    err = f"検証不能（ソース未接続/通信エラー）: `{uri}` ({rec.get('error', err_kind)})"
                    network_errors.append(err)
                    errors.append(err)
                    results.append(
                        {
                            "uri": uri,
                            "exists": None,
                            "error_kind": err_kind,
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
            clean_ex = excerpt.strip("…・.「」『』\"' \t\r\n")
            norm_ex = _norm_for_match(clean_ex)
            if not norm_ex or (require_excerpt and len(norm_ex) < 8):
                if require_excerpt:
                    snippet_match = "too_short"
                    errors.append(f"抜粋不足: `{uri}` の excerpt は原文から8文字以上の連続抜粋を記載してください。")
                else:
                    snippet_match = "skipped_empty"
            elif norm_ex in _norm_for_match(full_text):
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

    def verify_and_hydrate_packet(
        self,
        packet: ResearchPacket,
        *,
        seen_uris: set[str] | None = None,
    ) -> tuple[bool, list[str], ResearchPacket]:
        """関所1（ResearchPacket 専用）: 検証＋原文全文(full_text)の無改変自動添付を実行する。"""
        errors: list[str] = []
        if not packet.search_trace:
            errors.append("search_trace が空です。検索したソース・クエリ・収録範囲を必ず記録してください。")
        if not packet.authorities:
            errors.append("authorities が0件です。根拠となる一次資料URIを1件以上含めてください。")

        check = self.verify_and_hydrate_citations(
            [{"uri": a.uri, "excerpt": a.excerpt} for a in packet.authorities],
            require_excerpt=True,
            seen_uris=seen_uris,
        )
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
