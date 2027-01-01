"""Web Search Client (SearXNG) + SQLite Cache + SSRF-safe Page/PDF Extractor.

Security & provenance guarantees:
  - Queries are screened/abstracted by the local LLM before reaching SearXNG.
  - Every returned search hit is cached in local SQLite under a deterministic URI `web:W<8hex>`.
  - `fetch_page` ONLY accepts https:// URLs resolving to public (non-private, non-loopback,
    non-link-local, non-CGNAT/Tailscale) IP addresses, re-checking redirects against SSRF.
  - Results carry a clear `source_tier` label so primary DB authorities and external Web
    commentary (law firm newsletters, articles, etc.) are always visually separated.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import html
import ipaddress
import pathlib
import re
import socket
import sqlite3
import urllib.parse
from html.parser import HTMLParser
from typing import Any

import httpx

from .query_utils import safe_external_url

_OFFICIAL_SUFFIXES = (".go.jp", ".courts.go.jp", ".boj.or.jp")
_SRO_DOMAINS = (
    "jpx.co.jp",
    "jsda.or.jp",
    "zenginkyo.or.jp",
    "toushin.or.jp",
    "imaj.or.jp",
    "t2fifa.or.jp",
    "ffaj.or.jp",
    "jstoa.or.jp",
    "jfim.or.jp",
    "j-fsa.or.jp",
    "jasdec.com",
    "flb.gr.jp",
    "caml.co.jp",
)
_LAW_FIRM_HINTS = (
    "nishimura.com",
    "amt-law.com",
    "morihamada.com",
    "noandt.com",
    "tmi.gr.jp",
    "ohebashi.com",
    "city-yuwa.com",
    "atsumilaw.com",
    "nagashima",
    "miura-partners",
    "zeLo",
    "law.co.jp",
    "legal",
    "法律事務所",
    "弁護士",
    "法務",
)

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en;q=0.9",
}


def make_web_id(url: str) -> str:
    h = hashlib.sha1((url or "").strip().encode("utf-8")).hexdigest()[:8]
    return f"W{h}"


def classify_web_tier(url: str, title: str = "") -> tuple[str, str]:
    """Classify a web URL into a soft informational tier (NO hard whitelist blocking)."""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        host = ""
    if any(host == s.lstrip(".") or host.endswith(s) for s in _OFFICIAL_SUFFIXES):
        return "official_gov", "公的機関Web"
    if any(host == d or host.endswith("." + d) for d in _SRO_DOMAINS):
        return "sro_exchange", "自主規制・取引所Web"
    blob = f"{host} {title}".lower()
    if any(h.lower() in blob for h in _LAW_FIRM_HINTS):
        return "law_firm_or_pro", "法律事務所・実務解説"
    return "web_general", "Web参考情報"


def _is_public_ip(ip_str: str) -> bool:
    """Strictly verify IP is globally routable (blocks loopback, RFC1918, link-local, CGNAT/Tailscale 100.64/10, ULA)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    # Explicitly block CGNAT / Tailscale 100.64.0.0/10 on IPv4
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.IPv4Network("100.64.0.0/10"):
        return False
    return ip.is_global


def _validate_public_https_url(url: str) -> tuple[bool, str]:
    safe = safe_external_url(url)
    if not safe:
        return False, "only_https_urls_allowed"
    parsed = urllib.parse.urlparse(safe)
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "ip6-localhost") or host.endswith(".local"):
        return False, "private_host_blocked"
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError:
        return False, "dns_resolution_failed"
    if not infos:
        return False, "dns_empty"
    for info in infos:
        ip_str = str(info[4][0])
        if not _is_public_ip(ip_str):
            return False, f"non_public_ip_blocked:{ip_str}"
    return True, safe


class _SimpleHtmlTextExtractor(HTMLParser):
    """Stdlib HTML text extractor (zero extra dependency; skips script/style/nav/header/footer)."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "nav", "header", "footer", "aside", "svg"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "h1", "h2", "h3", "h4", "tr", "br", "article", "section"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            txt = data.strip()
            if txt:
                self._parts.append(txt + " ")

    def get_text(self) -> str:
        raw = html.unescape("".join(self._parts))
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        lines = [ln for ln in lines if len(ln) >= 2]
        return "\n".join(lines)


def _extract_html_text(raw_bytes: bytes, content_type: str = "") -> str:
    enc = "utf-8"
    m = re.search(r"charset=([A-Za-z0-9_\-]+)", content_type or "", re.IGNORECASE)
    if m:
        enc = m.group(1)
    try:
        text = raw_bytes.decode(enc, errors="replace")
    except LookupError:
        text = raw_bytes.decode("utf-8", errors="replace")
    parser = _SimpleHtmlTextExtractor()
    parser.feed(text)
    return parser.get_text()


def _extract_pdf_bytes(raw_bytes: bytes, max_pages: int = 8, max_chars: int = 6000) -> str:
    if not raw_bytes.startswith(b"%PDF"):
        return ""
    # Try PyMuPDF first, then pypdf
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        out: list[str] = []
        for i in range(min(len(doc), max_pages)):
            t = re.sub(r"\s+", " ", doc[i].get_text("text") or "").strip()
            if t:
                out.append(t)
            if sum(len(x) for x in out) >= max_chars:
                break
        doc.close()
        return "\n".join(out)[:max_chars]
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        import io

        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(raw_bytes))
        out = []
        for i in range(min(len(reader.pages), max_pages)):
            t = re.sub(r"\s+", " ", reader.pages[i].extract_text() or "").strip()
            if t:
                out.append(t)
            if sum(len(x) for x in out) >= max_chars:
                break
        return "\n".join(out)[:max_chars]
    except (ImportError, OSError, RuntimeError, ValueError):
        return ""


class WebSearchClient:
    """SearXNG-backed Web Search client with local SQLite cache & deterministic `web:W<hash>` URIs."""

    def __init__(
        self,
        cache_db_path: pathlib.Path,
        *,
        enabled: bool = False,
        provider: str = "searxng",
        searxng_url: str = "http://127.0.0.1:8888",
        timeout_sec: float = 12.0,
        max_results: int = 8,
        allow_page_fetch: bool = True,
    ) -> None:
        self.cache_db_path = cache_db_path
        self.enabled = enabled
        self.provider = provider
        self.searxng_url = searxng_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_results = max_results
        self.allow_page_fetch = allow_page_fetch
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        con = sqlite3.connect(self.cache_db_path, timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=5000;")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def _init_db(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS web_item (
                    web_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    title TEXT NOT NULL,
                    snippet TEXT NOT NULL DEFAULT '',
                    body_text TEXT NOT NULL DEFAULT '',
                    body_source TEXT NOT NULL DEFAULT 'snippet_only',
                    source_tier TEXT NOT NULL DEFAULT 'web_general',
                    tier_label TEXT NOT NULL DEFAULT 'Web参考情報',
                    screened_query TEXT NOT NULL DEFAULT '',
                    published_date TEXT,
                    fetched_at TEXT NOT NULL
                );
                """
            )

    def probe_online(self, timeout: float = 1.0) -> bool:
        if not self.enabled:
            return False
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(f"{self.searxng_url}/healthz")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    def coverage(self) -> dict[str, Any]:
        cached_cnt = 0
        try:
            with self._connect() as con:
                row = con.execute("SELECT count(*) FROM web_item").fetchone()
                cached_cnt = int(row[0] or 0)
        except sqlite3.Error:
            pass
        online = self.probe_online(timeout=0.8) if self.enabled else False
        return {
            "enabled": self.enabled,
            "available": bool(self.enabled and online),
            "online": online,
            "provider": self.provider,
            "cached_items": cached_cnt,
            "note": (
                f"SearXNG ({cached_cnt}件キャッシュ)"
                if (self.enabled and online)
                else ("Web検索無効 (設定OFF)" if not self.enabled else "SearXNG未起動")
            ),
        }

    def search(
        self,
        safe_query: str,
        *,
        limit: int | None = None,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "error": "web_search_disabled",
                "error_kind": "offline",
                "note": "Web検索は設定で無効化されています。",
            }
        q = (safe_query or "").strip()
        if not q:
            return {
                "available": True,
                "total": 0,
                "items": [],
                "screened_query": "",
                "note": "検索語が空です。",
            }

        cap = max(1, min(int(limit or self.max_results), 12))
        url = f"{self.searxng_url}/search"
        params = {
            "q": q,
            "format": "json",
            "language": "ja-JP",
        }
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "screened_query": q,
                "error": f"searxng_error:{type(exc).__name__}",
                "error_kind": "network",
            }

        raw_results = payload.get("results") or []
        now_iso = dt.datetime.now(dt.UTC).isoformat()
        items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        with self._connect() as con:
            for r in raw_results:
                if len(items) >= cap:
                    break
                raw_url = safe_external_url(str(r.get("url") or ""))
                if not raw_url:
                    continue
                wid = make_web_id(raw_url)
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)
                title = re.sub(r"\s+", " ", str(r.get("title") or raw_url)).strip()[:200]
                snippet = re.sub(r"\s+", " ", str(r.get("content") or "")).strip()[:400]
                domain = (urllib.parse.urlparse(raw_url).hostname or "").lower()
                tier, tier_label = classify_web_tier(raw_url, title)
                pub_date = str(r.get("publishedDate") or "")[:10] or None

                existing = con.execute(
                    "SELECT body_text, body_source FROM web_item WHERE web_id = ?",
                    (wid,),
                ).fetchone()
                if existing is None:
                    con.execute(
                        """
                        INSERT INTO web_item(
                            web_id, url, domain, title, snippet, body_text, body_source,
                            source_tier, tier_label, screened_query, published_date, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, '', 'snippet_only', ?, ?, ?, ?, ?)
                        """,
                        (
                            wid,
                            raw_url,
                            domain,
                            title,
                            snippet,
                            tier,
                            tier_label,
                            q,
                            pub_date,
                            now_iso,
                        ),
                    )
                else:
                    con.execute(
                        """
                        UPDATE web_item SET title = ?, snippet = ?, source_tier = ?,
                            tier_label = ?, screened_query = ?, fetched_at = ?
                        WHERE web_id = ?
                        """,
                        (title, snippet, tier, tier_label, q, now_iso, wid),
                    )

                items.append(
                    {
                        "uri": f"web:{wid}",
                        "web_id": wid,
                        "source_type": "web",
                        "source_tier": tier,
                        "tier_label": tier_label,
                        "domain": domain,
                        "title": title,
                        "url": raw_url,
                        "date": pub_date,
                        "snippet": snippet,
                    }
                )

        return {
            "available": True,
            "total": len(raw_results),
            "shown": len(items),
            "screened_query": q,
            "items": items,
            "coverage_note": f"Web検索（抽象化クエリ: `{q}` / 参考情報）",
        }

    def fetch_page(self, web_id_or_uri: str, max_chars: int = 5000) -> dict[str, Any]:
        """Fetch & cache full HTML/PDF text for a previously discovered `web:W<hash>` item (SSRF-protected)."""
        if not self.enabled or not self.allow_page_fetch:
            return {
                "found": False,
                "error": "web_page_fetch_disabled",
                "error_kind": "offline",
            }
        wid = (web_id_or_uri or "").strip()
        if wid.lower().startswith("web:"):
            wid = wid.split(":", 1)[1]
        if not re.fullmatch(r"W[0-9a-f]{8}", wid):
            return {
                "found": False,
                "error": f"invalid_web_id:{web_id_or_uri}",
                "error_kind": "not_found",
            }

        with self._connect() as con:
            row = con.execute("SELECT * FROM web_item WHERE web_id = ?", (wid,)).fetchone()
        if not row:
            return {
                "found": False,
                "error": f"web_id_{wid}_not_in_search_cache",
                "error_kind": "not_found",
            }
        if row["body_text"]:
            return self.get_text(wid)

        target_url = str(row["url"])
        # Re-validate public IP on every redirect hop (max 3 hops) to defeat DNS/redirect SSRF
        cur_url = target_url
        raw_bytes = b""
        content_type = ""
        try:
            with httpx.Client(
                timeout=self.timeout_sec,
                headers=_BROWSER_HEADERS,
                follow_redirects=False,
            ) as client:
                for _ in range(4):
                    ok, safe_or_err = _validate_public_https_url(cur_url)
                    if not ok:
                        return {
                            "found": False,
                            "error": f"ssrf_blocked:{safe_or_err}",
                            "error_kind": "not_found",
                        }
                    with client.stream("GET", safe_or_err) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308):
                            loc = resp.headers.get("location") or ""
                            cur_url = urllib.parse.urljoin(safe_or_err, loc)
                            continue
                        resp.raise_for_status()
                        content_type = resp.headers.get("content-type") or ""
                        chunks: list[bytes] = []
                        total = 0
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            chunks.append(chunk)
                            total += len(chunk)
                            if total > 4 * 1024 * 1024:  # 4MB cap
                                break
                        raw_bytes = b"".join(chunks)
                        break
        except (httpx.HTTPError, OSError) as exc:
            # Fall back cleanly to cached search snippet
            res = self.get_text(wid)
            res["fetch_warning"] = f"page_fetch_failed:{type(exc).__name__}"
            return res

        low_url = cur_url.lower().split("?", 1)[0]
        is_pdf = (
            ("application/pdf" in content_type.lower()) or low_url.endswith(".pdf") or raw_bytes.startswith(b"%PDF")
        )
        if is_pdf:
            extracted = _extract_pdf_bytes(raw_bytes, max_chars=max_chars)
            body_src = "pdf" if extracted else "snippet_only"
        else:
            extracted = _extract_html_text(raw_bytes, content_type)[:max_chars]
            body_src = "html" if extracted else "snippet_only"

        if extracted:
            now_iso = dt.datetime.now(dt.UTC).isoformat()
            with self._connect() as con:
                con.execute(
                    "UPDATE web_item SET body_text = ?, body_source = ?, fetched_at = ? WHERE web_id = ?",
                    (extracted, body_src, now_iso, wid),
                )
        return self.get_text(wid)

    def get_text(self, web_id: str) -> dict[str, Any]:
        """Resolve a cached `web:W<hash>` item deterministically from local SQLite."""
        wid = (web_id or "").strip()
        if wid.lower().startswith("web:"):
            wid = wid.split(":", 1)[1]
        with self._connect() as con:
            r = con.execute("SELECT * FROM web_item WHERE web_id = ?", (wid,)).fetchone()
        if not r:
            return {
                "found": False,
                "error": f"web_id_{wid}_not_found",
                "error_kind": "not_found",
            }
        body = (r["body_text"] or "").strip()
        snip = (r["snippet"] or "").strip()
        parts = [f"【{r['tier_label']}】{r['title']} ({r['domain']})"]
        if r["published_date"]:
            parts.append(f"公表日: {r['published_date']}")
        if body:
            parts.append(f"【本文抜粋】\n{body}")
        elif snip:
            parts.append(f"【検索スニペット】\n{snip}")
        parts.append(f"URL: {r['url']}")
        return {
            "found": True,
            "uri": f"web:{r['web_id']}",
            "source_type": "web",
            "web_id": r["web_id"],
            "source_tier": r["source_tier"],
            "tier_label": r["tier_label"],
            "domain": r["domain"],
            "title": r["title"],
            "as_of": r["published_date"],
            "snippet": snip,
            "body_text": body,
            "body_source": r["body_source"],
            "screened_query": r["screened_query"],
            "source_url": safe_external_url(r["url"]),
            "full_text": "\n\n".join(parts),
        }
