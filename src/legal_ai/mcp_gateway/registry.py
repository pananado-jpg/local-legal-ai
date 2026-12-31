"""Extensible SourceRegistry mapping Unified Legal URI schemes to resolvers (S-1).

Adding a new legal knowledge source (e.g. `fsa_gl` for FSA Supervisory Guidelines)
requires only registering its scheme resolver here without modifying Gate 1 or BFF.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .uri import parse_unified_uri

SourceResolver = Callable[[dict[str, Any], int], dict[str, Any]]


class SourceRegistry:
    """Registry of supported Unified Legal URI schemes and their deterministic resolvers."""

    def __init__(self) -> None:
        self._resolvers: dict[str, SourceResolver] = {}

    def register(self, scheme: str, resolver: SourceResolver) -> None:
        key = scheme.strip().lower()
        if not key:
            raise ValueError("scheme must be non-empty")
        self._resolvers[key] = resolver

    def schemes(self) -> frozenset[str]:
        return frozenset(self._resolvers.keys())

    def is_supported(self, scheme: str) -> bool:
        return scheme.strip().lower() in self._resolvers

    def get_text(self, uri: str, context_window: int = 1) -> dict[str, Any]:
        parsed = parse_unified_uri(uri, allowed_schemes=self.schemes())
        scheme = parsed.get("scheme", "invalid")
        if not parsed.get("supported"):
            err_kind = "unsupported_scheme" if scheme != "invalid" else "invalid_uri"
            return {
                "found": False,
                "uri": uri,
                "error": f"{err_kind}: {uri}",
                "error_kind": err_kind,
            }
        resolver = self._resolvers.get(scheme)
        if resolver is None:
            return {
                "found": False,
                "uri": uri,
                "error": f"unsupported_scheme: {uri}",
                "error_kind": "unsupported_scheme",
            }
        res = resolver(parsed, context_window)
        if not res.get("found") and "error_kind" not in res:
            res = dict(res)
            res["error_kind"] = "not_found"
        return res
