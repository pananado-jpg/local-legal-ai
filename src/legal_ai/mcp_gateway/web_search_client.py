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
_LAW_FIRM_DOMAINS = (
    "nishimura.com",
    "amt-law.com",
    "morihamada.com",
    "mhmjapan.com",
    "noandt.com",
    "tmi.gr.jp",
    "ohebashi.com",
    "city-yuwa.com",
    "atsumilaw.com",
    "nagashima.com",
    "miura-partners.com",
    "zelojapan.com",
    "shojihomu.co.jp",
    "shojihomu-portal.jp",
    "jurist.co.jp",
    "businesslawyers.jp",
)

_TIER_PRIORITY = {
    "official_gov": 0,
    "sro_exchange": 1,
    "law_firm_or_pro": 2,
    "web_general": 3,
}

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en;q=0.9",
}


def make_web_id(url: str) -> str:
    """M9: 64-bit SHA-256 deterministic web ID (`W<16hex>`)."""
    h = hashlib.sha256((url or "").strip().encode("utf-8")).hexdigest()[:16]
    return f"W{h}"


def classify_web_tier(url: str, title: str = "") -> tuple[str, str]:
    """Classify a web URL into a soft informational tier strictly by validated hostname (M-7 & L-1)."""
    safe = safe_external_url(url)
    if not safe:
        return "web_general", "Web参考情報"
    try:
        host = (urllib.parse.urlparse(safe).hostname or "").lower().rstrip(".")
    except ValueError:
        host = ""
    if not host:
        return "web_general", "Web参考情報"
    if any(host == s.lstrip(".") or host.endswith(s) for s in _OFFICIAL_SUFFIXES):
        return "official_gov", "公的機関Web"
    if any(host == d or host.endswith("." + d) for d in _SRO_DOMAINS):
        return "sro_exchange", "自主規制・取引所Web"
    if any(host == d or host.endswith("." + d) for d in _LAW_FIRM_DOMAINS):
        return "law_firm_or_pro", "法律事務所・実務解説"
    return "web_general", "Web参考情報"


def _is_public_ip(ip_str: str) -> bool:
    """Strictly verify IP is globally routable (blocks loopback, RFC1918, link-local, site-local IPv6, CGNAT/Tailscale 100.64/10, ULA)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    # M4: Block deprecated IPv6 site-local fec0::/10 as well
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local:
        return False
    # Explicitly block CGNAT / Tailscale 100.64.0.0/10 on IPv4
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.IPv4Network("100.64.0.0/10"):
        return False
    return ip.is_global


def _validate_public_https_url(url: str) -> tuple[bool, str, str]:
    """Validate URL is https:// with all resolved DNS A/AAAA records strictly public.
    Returns (ok, safe_url_or_error, pinned_ip).
    """
    safe = safe_external_url(url)
    if not safe:
        return False, "only_https_urls_allowed", ""
    parsed = urllib.parse.urlparse(safe)
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "ip6-localhost") or host.endswith(".local"):
        return False, "private_host_blocked", ""
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError:
        return False, "dns_resolution_failed", ""
    if not infos:
        return False, "dns_empty", ""
    pinned_ip = ""
    for info in infos:
        ip_str = str(info[4][0])
        if not _is_public_ip(ip_str):
            return False, f"non_public_ip_blocked:{ip_str}", ""
        if not pinned_ip:
            pinned_ip = ip_str
    return True, safe, pinned_ip


class _SimpleHtmlTextExtractor(HTMLParser):
    """Stdlib HTML text extractor (zero extra dependency; skips script/style/nav/header/footer)."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "nav", "header", "footer", "aside", "svg"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "h1", "h2", "h3", "h4", "tr", "br", "article", "section"})

    def __init__(self, *, skip_tags: frozenset[str] | None = None) -> None:
        super().__init__()
        self._skip_tags = skip_tags if skip_tags is not None else self._SKIP_TAGS
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._skip_tags:
            self._skip_depth += 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._skip_tags and self._skip_depth > 0:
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


_META_CHARSET_RE = re.compile(rb"<meta[^>]+charset=['\"]?\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)
_MINIMAL_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg"})


def _extract_html_text(raw_bytes: bytes, content_type: str = "") -> str:
    enc = ""
    m = re.search(r"charset=([A-Za-z0-9_\-]+)", content_type or "", re.IGNORECASE)
    if m:
        enc = m.group(1)
    if not enc:
        # M6: Detect <meta charset="Shift_JIS"> / <meta http-equiv="Content-Type" ... charset=...> in head
        mm = _META_CHARSET_RE.search(raw_bytes[:4096])
        if mm:
            enc = mm.group(1).decode("ascii", errors="ignore")
    if not enc:
        enc = "utf-8"
    if enc.lower() in ("shift_jis", "shift-jis", "sjis", "x-sjis"):
        enc = "cp932"
    try:
        text = raw_bytes.decode(enc, errors="replace")
    except LookupError:
        text = raw_bytes.decode("utf-8", errors="replace")
    parser = _SimpleHtmlTextExtractor()
    parser.feed(text)
    extracted = parser.get_text()
    if not extracted:
        # M6: Fallback when an unclosed <nav>/<header> swallows the page body
        fb_parser = _SimpleHtmlTextExtractor(skip_tags=_MINIMAL_SKIP_TAGS)
        fb_parser.feed(text)
        extracted = fb_parser.get_text()
    return extracted


_PDF_TITLE_PREFIX_RE = re.compile(r"^(?:(?:\[PDF\]|\(PDF\)|【PDF】)\s*|PDF\s+)+", re.IGNORECASE)


def _clean_fetched_pdf_title(existing_title: str, extracted_text: str) -> str:
    """R9-M2 & L-3: Strip only bracketed [PDF] or 'PDF ' prefix (never 'PDFによる...'), and accept a PDF line ONLY if it extends the truncated title stem."""
    cur = _PDF_TITLE_PREFIX_RE.sub("", (existing_title or "").strip()).strip()
    cur = re.sub(r"\s+", " ", cur)
    if cur.endswith(("...", "…", "..")) and extracted_text:
        stem = cur.rstrip(".… ").strip()
        if len(stem) >= 6:
            for raw_line in extracted_text.splitlines()[:12]:
                line = re.sub(r"\s+", " ", raw_line).strip(" ・|-―—\u3000")
                if len(stem) <= len(line) <= 90 and line.startswith(stem):
                    return line
    return cur or existing_title or ""


def _extract_pdf_bytes(raw_bytes: bytes, max_pages: int = 8, max_chars: int = 6000) -> str:
    if not raw_bytes.startswith(b"%PDF"):
        return ""
    # Try PyMuPDF first, then pypdf (M3: catch all parser errors including PdfReadError)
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
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        out = []
        for i in range(min(len(reader.pages), max_pages)):
            t = re.sub(r"\s+", " ", reader.pages[i].extract_text() or "").strip()
            if t:
                out.append(t)
            if sum(len(x) for x in out) >= max_chars:
                break
        return "\n".join(out)[:max_chars]
    except Exception:  # noqa: BLE001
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
                    fetched_at TEXT NOT NULL,
                    body_fetched_at TEXT
                );
                """
            )
            cols = {str(r[1]) for r in con.execute("PRAGMA table_info(web_item)").fetchall()}
            if "body_fetched_at" not in cols:
                con.execute("ALTER TABLE web_item ADD COLUMN body_fetched_at TEXT")
            if "final_url" not in cols:
                con.execute("ALTER TABLE web_item ADD COLUMN final_url TEXT")

    def probe_online(self, timeout: float = 1.0) -> bool:
        if not self.enabled:
            return False
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client:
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
            with httpx.Client(timeout=self.timeout_sec, trust_env=False) as client:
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

        # Deduplicate & tier-rerank top candidates so official_gov / sro_exchange / law_firm_or_pro
        # consistently rank above generic noise pages (e.g. kanji dictionaries) while preserving
        # original engine order within each tier.
        candidates: list[tuple[int, int, dict[str, Any]]] = []
        seen_ids: set[str] = set()
        for idx, r in enumerate(raw_results[: max(cap * 5, 30)]):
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
            candidates.append(
                (
                    _TIER_PRIORITY.get(tier, 3),
                    idx,
                    {
                        "wid": wid,
                        "raw_url": raw_url,
                        "title": title,
                        "snippet": snippet,
                        "domain": domain,
                        "tier": tier,
                        "tier_label": tier_label,
                        "pub_date": pub_date,
                    },
                )
            )
        candidates.sort(key=lambda t: (t[0], t[1]))
        selected = [c[2] for c in candidates[:cap]]

        items: list[dict[str, Any]] = []
        try:
            with self._connect() as con:
                for cand in selected:
                    wid = cand["wid"]
                    raw_url = cand["raw_url"]
                    title = cand["title"]
                    snippet = cand["snippet"]
                    domain = cand["domain"]
                    tier = cand["tier"]
                    tier_label = cand["tier_label"]
                    pub_date = cand["pub_date"]

                    # H2/M5/M6/M9: Atomic UPSERT; never overwrite mismatched URL, never overwrite non-empty snippet, never store cross-matter query
                    con.execute(
                        """
                        INSERT INTO web_item(
                            web_id, url, domain, title, snippet, body_text, body_source,
                            source_tier, tier_label, screened_query, published_date, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, '', 'snippet_only', ?, ?, '', ?, ?)
                        ON CONFLICT(web_id) DO UPDATE SET
                            title = CASE WHEN web_item.title = '' THEN excluded.title ELSE web_item.title END,
                            snippet = CASE WHEN web_item.snippet = '' THEN excluded.snippet ELSE web_item.snippet END,
                            fetched_at = excluded.fetched_at
                        WHERE web_item.url = excluded.url
                        """,
                        (
                            wid,
                            raw_url,
                            domain,
                            title,
                            snippet,
                            tier,
                            tier_label,
                            pub_date,
                            now_iso,
                        ),
                    )
                    stored = con.execute(
                        "SELECT url, domain, source_tier, tier_label FROM web_item WHERE web_id = ?",
                        (wid,),
                    ).fetchone()
                    if stored and str(stored["url"]) != raw_url:
                        continue

                    items.append(
                        {
                            "uri": f"web:{wid}",
                            "web_id": wid,
                            "source_type": "web",
                            "source_tier": str(stored["source_tier"]) if stored else tier,
                            "tier_label": str(stored["tier_label"]) if stored else tier_label,
                            "domain": str(stored["domain"]) if stored else domain,
                            "title": title,
                            "url": str(stored["url"]) if stored else raw_url,
                            "date": pub_date,
                            "snippet": snippet,
                        }
                    )
        except sqlite3.Error as exc:
            return {
                "available": False,
                "total": 0,
                "items": [],
                "screened_query": q,
                "error": f"web_cache_db_error:{type(exc).__name__}",
                "error_kind": "db_unavailable",
            }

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
        if not re.fullmatch(r"W[0-9a-f]{8}(?:[0-9a-f]{8})?", wid):
            return {
                "found": False,
                "error": f"invalid_web_id:{web_id_or_uri}",
                "error_kind": "not_found",
            }

        try:
            with self._connect() as con:
                row = con.execute("SELECT * FROM web_item WHERE web_id = ?", (wid,)).fetchone()
        except sqlite3.Error as exc:
            return {
                "found": False,
                "error": f"web_cache_db_error:{type(exc).__name__}",
                "error_kind": "db_unavailable",
            }
        if not row:
            return {
                "found": False,
                "error": f"web_id_{wid}_not_in_search_cache",
                "error_kind": "not_found",
            }
        # M6: Respect 7-day TTL on cached body_text using body_fetched_at
        if row["body_text"]:
            bf_at = str(row["body_fetched_at"] or row["fetched_at"] or "")
            fresh = False
            if bf_at:
                try:
                    dt_bf = dt.datetime.fromisoformat(bf_at)
                    if dt_bf.tzinfo is None:
                        dt_bf = dt_bf.replace(tzinfo=dt.UTC)
                    fresh = (dt.datetime.now(dt.UTC) - dt_bf).total_seconds() < 7 * 86400
                except ValueError:
                    fresh = False
            if fresh:
                return self.get_text(wid)

        target_url = str(row["url"])
        # M4/H5: Validate public IP on every redirect hop, connect directly to pinned IP with SNI/Host (trust_env=False),
        # and reclassify final domain & tier from the final destination URL.
        cur_url = target_url
        final_url = target_url
        raw_bytes = b""
        content_type = ""
        truncated_by_size = False
        max_bytes = 4 * 1024 * 1024
        try:
            with httpx.Client(
                timeout=self.timeout_sec,
                headers=_BROWSER_HEADERS,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                for _ in range(4):
                    ok, safe_or_err, pinned_ip = _validate_public_https_url(cur_url)
                    if not ok:
                        return {
                            "found": False,
                            "error": f"ssrf_blocked:{safe_or_err}",
                            "error_kind": "not_found",
                        }
                    final_url = safe_or_err
                    pu = urllib.parse.urlparse(safe_or_err)
                    orig_host = pu.hostname or ""
                    port = pu.port or 443
                    ip_netloc = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
                    if port != 443:
                        ip_netloc = f"{ip_netloc}:{port}"
                    pinned_url = urllib.parse.urlunparse(
                        (
                            "https",
                            ip_netloc,
                            pu.path or "/",
                            pu.params,
                            pu.query,
                            "",
                        )
                    )
                    host_hdr = orig_host if port == 443 else f"{orig_host}:{port}"
                    with client.stream(
                        "GET",
                        pinned_url,
                        headers={"Host": host_hdr},
                        extensions={"sni_hostname": orig_host.encode("idna")},
                    ) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308):
                            loc = resp.headers.get("location") or ""
                            cur_url = urllib.parse.urljoin(safe_or_err, loc)
                            continue
                        resp.raise_for_status()
                        content_type = resp.headers.get("content-type") or ""
                        chunks: list[bytes] = []
                        total = 0
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            total += len(chunk)
                            if total > max_bytes:
                                truncated_by_size = True
                                break
                            chunks.append(chunk)
                        raw_bytes = b"".join(chunks)
                        break
        except (httpx.HTTPError, OSError) as exc:
            res = self.get_text(wid)
            res["fetch_warning"] = f"page_fetch_failed:{type(exc).__name__}"
            return res

        # H5: Reclassify final destination URL/domain/tier so cross-domain redirects can never impersonate official domains
        final_domain = (urllib.parse.urlparse(final_url).hostname or "").lower()
        final_tier, final_tier_label = classify_web_tier(final_url, str(row["title"]))
        orig_domain = str(row["domain"] or "").lower()

        low_url = final_url.lower().split("?", 1)[0]
        is_pdf = (
            ("application/pdf" in content_type.lower()) or low_url.endswith(".pdf") or raw_bytes.startswith(b"%PDF")
        )
        fetch_warning: str | None = None
        if is_pdf:
            if truncated_by_size:
                extracted = ""
                body_src = "snippet_only"
                fetch_warning = "pdf_too_large"
            else:
                extracted = _extract_pdf_bytes(raw_bytes, max_chars=max_chars)
                body_src = "pdf" if extracted else "snippet_only"
                if not extracted:
                    fetch_warning = "pdf_extract_failed"
        else:
            extracted = _extract_html_text(raw_bytes, content_type)[:max_chars]
            body_src = "html" if extracted else "snippet_only"
            if not extracted:
                fetch_warning = "html_extract_empty"

        cleaned_title = (
            _clean_fetched_pdf_title(str(row["title"] or ""), extracted)
            if (is_pdf and extracted)
            else str(row["title"] or "")
        )
        now_iso = dt.datetime.now(dt.UTC).isoformat()
        try:
            with self._connect() as con:
                if extracted:
                    # R9-M5: Keep `url` as original identity key and store redirected destination in `final_url` so redirected pages never vanish from later searches
                    con.execute(
                        """
                        UPDATE web_item
                        SET final_url = ?, domain = ?, title = ?, source_tier = ?, tier_label = ?,
                            body_text = ?, body_source = ?, body_fetched_at = ?, fetched_at = ?
                        WHERE web_id = ?
                        """,
                        (
                            final_url,
                            final_domain,
                            cleaned_title,
                            final_tier,
                            final_tier_label,
                            extracted,
                            body_src,
                            now_iso,
                            now_iso,
                            wid,
                        ),
                    )
                elif final_domain != orig_domain or final_url != str(row["url"] or ""):
                    con.execute(
                        """
                        UPDATE web_item
                        SET final_url = ?, domain = ?, source_tier = ?, tier_label = ?, fetched_at = ?
                        WHERE web_id = ?
                        """,
                        (
                            final_url,
                            final_domain,
                            final_tier,
                            final_tier_label,
                            now_iso,
                            wid,
                        ),
                    )
        except sqlite3.Error as exc:
            res = self.get_text(wid)
            res["fetch_warning"] = f"web_cache_write_failed:{type(exc).__name__}"
            return res

        res = self.get_text(wid)
        if fetch_warning:
            res["fetch_warning"] = fetch_warning
        return res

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
        parts = [f"{r['title']} ({r['domain']})"]
        if r["published_date"]:
            parts.append(f"公表日: {r['published_date']}")
        if body:
            parts.append(f"【本文抜粋】\n{body}")
        elif snip:
            parts.append(f"【検索スニペット】\n{snip}")
        eff_url = (r["final_url"] if "final_url" in r.keys() and r["final_url"] else None) or r["url"]
        parts.append(f"URL: {eff_url}")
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
            "source_url": safe_external_url(eff_url),
            "full_text": "\n\n".join(parts),
        }
