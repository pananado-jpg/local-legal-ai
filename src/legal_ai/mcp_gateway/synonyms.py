"""Financial/legal synonym expansion using synonyms.yaml (246-line FSA thesaurus)."""

from __future__ import annotations

import pathlib
import re
import unicodedata
from typing import Any

import yaml


def squash(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


class SynonymExpander:
    def __init__(self, yaml_path: pathlib.Path | None = None) -> None:
        self.groups: list[dict[str, Any]] = []
        if yaml_path and yaml_path.exists():
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or []
            for entry in raw:
                if not isinstance(entry, dict) or not entry.get("canonical"):
                    continue
                canonical = str(entry["canonical"]).strip()
                aliases = [
                    re.sub(r"[（(].*?[）)]$", "", str(a)).strip()
                    for a in (entry.get("aliases") or [])
                    if a
                ]
                terms = list(dict.fromkeys([canonical] + [a for a in aliases if a]))
                self.groups.append(
                    {
                        "canonical": canonical,
                        "terms": terms,
                        "terms_norm": [squash(t).lower() for t in terms],
                        "description": str(entry.get("description") or "").strip(),
                    }
                )

    def expand_term(self, term: str) -> dict[str, Any]:
        q = squash(term).lower()
        expanded: list[str] = [term.strip()] if term.strip() else []
        matched_entries: list[dict[str, Any]] = []
        for g in self.groups:
            if q in g["terms_norm"]:
                expanded.extend(g["terms"])
                matched_entries.append(
                    {
                        "canonical": g["canonical"],
                        "terms": g["terms"],
                        "description": g["description"][:200],
                    }
                )
        return {
            "input": term,
            "expanded": list(dict.fromkeys(expanded)),
            "matched": matched_entries,
        }

    def expand_text(self, text: str) -> dict[str, Any]:
        """相談文全体からシソーラス一致語を自動検出して展開する。"""
        q = squash(text).lower()
        hits: list[dict[str, Any]] = []
        added_terms: list[str] = []
        for g in self.groups:
            matched_alias = next(
                (
                    orig
                    for orig, norm in zip(g["terms"], g["terms_norm"])
                    if len(norm) >= 2 and norm in q
                ),
                None,
            )
            if matched_alias:
                hits.append(
                    {
                        "matched_in_query": matched_alias,
                        "canonical": g["canonical"],
                        "all_terms": g["terms"],
                        "description": g["description"][:200],
                    }
                )
                added_terms.extend(g["terms"])
        return {
            "hits": hits,
            "expanded_terms": list(dict.fromkeys(added_terms)),
        }
