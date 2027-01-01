"""Template-driven deterministic Legal Writing subsystem (DraftingBundle -> Structured JSON -> Docx)."""

from .registry import DocumentTemplate, TemplateRegistry

__all__ = ["DocumentTemplate", "TemplateRegistry"]
