"""Template Registry: discovers 3-part document templates (schema.json + template.docx + render.py)."""

from __future__ import annotations

import importlib.util
import json
import logging
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _basic_schema_validate(
    doc_json: dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    """Minimal template-agnostic JSON Schema validation when a template doesn't provide validate_json()."""
    if not isinstance(doc_json, dict):
        raise TypeError("structured output must be a JSON object")
    required = schema.get("required") or []
    missing = [k for k in required if k not in doc_json or doc_json[k] in (None, "")]
    if missing:
        raise ValueError(f"必須フィールドが不足しています: {', '.join(missing)}")
    props = schema.get("properties") or {}
    for k, spec in props.items():
        if k not in doc_json or doc_json[k] is None:
            continue
        expected = spec.get("type")
        val = doc_json[k]
        if expected == "array" and not isinstance(val, list):
            raise ValueError(f"フィールド `{k}` は配列である必要があります")
        if expected == "object" and not isinstance(val, dict):
            raise ValueError(f"フィールド `{k}` はオブジェクトである必要があります")
        if expected == "string" and not isinstance(val, str):
            raise ValueError(f"フィールド `{k}` は文字列である必要があります")
    return doc_json


@dataclass(frozen=True)
class DocumentTemplate:
    template_id: str
    name: str
    description: str
    is_default: bool
    font: str
    numbering_style: str
    root_dir: pathlib.Path
    schema_path: pathlib.Path
    docx_template_path: pathlib.Path
    render_script_path: pathlib.Path

    def load_schema(self) -> dict[str, Any]:
        return json.loads(self.schema_path.read_text(encoding="utf-8"))

    def load_module(self) -> ModuleType:
        spec = importlib.util.spec_from_file_location(
            f"legal_ai_template_{self.template_id}_render",
            self.render_script_path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(
                f"Failed to load template renderer: {self.render_script_path}"
            )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def load_renderer(self) -> Callable[..., dict[str, Any]]:
        module = self.load_module()
        fn = getattr(module, "render_docx", None)
        if not callable(fn):
            raise TypeError(
                f"Template renderer {self.render_script_path} missing render_docx()"
            )
        return fn

    def validate_json(self, doc_json: dict[str, Any]) -> dict[str, Any]:
        """Validate & normalize structured JSON using the template's own validator or schema.json."""
        module = self.load_module()
        validator = getattr(module, "validate_json", None)
        if callable(validator):
            return validator(doc_json)
        return _basic_schema_validate(doc_json, self.load_schema())

    def load_fallback_builder(self) -> Callable[[Any], dict[str, Any]] | None:
        """Optional template-specific deterministic fallback builder `build_fallback_json(bundle)`."""
        module = self.load_module()
        fn = getattr(module, "build_fallback_json", None)
        return fn if callable(fn) else None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "name": self.name,
            "description": self.description,
            "is_default": self.is_default,
            "font": self.font,
            "numbering_style": self.numbering_style,
        }


class TemplateRegistry:
    """Loads all self-contained templates from templates/<template_id>/."""

    def __init__(self, templates_dir: pathlib.Path) -> None:
        self.templates_dir = templates_dir
        self._templates: dict[str, DocumentTemplate] = {}
        self.reload()

    def reload(self) -> None:
        self._templates.clear()
        if not self.templates_dir.exists():
            return
        for child in sorted(self.templates_dir.iterdir()):
            if not child.is_dir():
                continue
            manifest_path = child / "manifest.yaml"
            schema_path = child / "schema.json"
            docx_path = child / "template.docx"
            render_path = child / "render.py"
            if not (
                manifest_path.exists()
                and schema_path.exists()
                and docx_path.exists()
                and render_path.exists()
            ):
                continue
            try:
                meta = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
                if not isinstance(meta, dict):
                    raise TypeError("manifest.yaml must be a YAML mapping")
            except (yaml.YAMLError, OSError, TypeError, ValueError) as exc:
                logger.warning(
                    "Skipping broken document template %s: %s", child.name, exc
                )
                continue
            tid = str(meta.get("id") or child.name).strip()
            self._templates[tid] = DocumentTemplate(
                template_id=tid,
                name=str(meta.get("name") or tid),
                description=str(meta.get("description") or ""),
                is_default=bool(meta.get("default", False)),
                font=str(meta.get("font") or "ＭＳ Ｐ明朝"),
                numbering_style=str(meta.get("numbering") or "1 -> (1) -> (i) -> (a)"),
                root_dir=child,
                schema_path=schema_path,
                docx_template_path=docx_path,
                render_script_path=render_path,
            )

    def list_templates(self) -> list[dict[str, Any]]:
        return [t.to_public_dict() for t in self._templates.values()]

    def get(self, template_id: str | None = None) -> DocumentTemplate:
        req_id = (template_id or "").strip()
        if req_id:
            if req_id in self._templates:
                return self._templates[req_id]
            raise KeyError(f"unknown_template:{req_id}")
        for t in self._templates.values():
            if t.is_default:
                return t
        if self._templates:
            return next(iter(self._templates.values()))
        raise FileNotFoundError(
            f"No valid document templates found in {self.templates_dir}"
        )
