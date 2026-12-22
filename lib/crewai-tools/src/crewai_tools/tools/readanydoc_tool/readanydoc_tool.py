"""CrewAI tools wrapping the optional ``readanydoc`` library."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, field_validator

from crewai_tools.security.safe_path import validate_file_path


_VALID_MODES = frozenset({"engine", "model-only"})


def _import_readanydoc() -> ModuleType:
    """Import ``readanydoc`` lazily or raise an actionable installation error."""
    try:
        return importlib.import_module("readanydoc")
    except ImportError as error:
        raise ImportError(
            "The 'readanydoc' package is required to use ReadAnyDoc tools. "
            "Install it with: pip install 'crewai-tools[readanydoc]' "
            "(or uv add 'crewai-tools[readanydoc]')."
        ) from error


def _validate_document_path(file_path: str, base_dir: str | None = None) -> str:
    """Validate containment, existence, and file type for a local document path."""
    if not file_path or not file_path.strip():
        raise ValueError("file_path must not be empty.")

    resolved_path = validate_file_path(file_path, base_dir=base_dir)
    target = Path(resolved_path)
    if not target.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")
    if not target.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    return resolved_path


def _serialize_bbox(bbox: Any) -> dict[str, Any] | None:
    """Convert a BoundingBox model, mapping, or object to a JSON-serializable dict."""
    if bbox is None:
        return None
    if hasattr(bbox, "model_dump"):
        return bbox.model_dump(exclude_none=True)
    if isinstance(bbox, dict):
        return {k: v for k, v in bbox.items() if v is not None}

    result: dict[str, Any] = {}
    for attr in ("page", "left", "top", "width", "height"):
        value = getattr(bbox, attr, None)
        if value is not None:
            result[attr] = value
    return result or None


def _serialize_citation(citation: Any) -> dict[str, Any]:
    """Convert a ReadAnyDoc Citation into a JSON-serializable dict."""
    if hasattr(citation, "model_dump"):
        return citation.model_dump(exclude_none=True)
    if isinstance(citation, dict):
        out = {k: v for k, v in citation.items() if k != "bbox" and v is not None}
        if "bbox" in citation:
            serialized_bbox = _serialize_bbox(citation["bbox"])
            if serialized_bbox is not None:
                out["bbox"] = serialized_bbox
        return out

    serialized: dict[str, Any] = {
        "content": getattr(citation, "content", "") or "",
    }
    serialized_bbox = _serialize_bbox(getattr(citation, "bbox", None))
    if serialized_bbox is not None:
        serialized["bbox"] = serialized_bbox
    for attr in ("confidence", "score"):
        value = getattr(citation, attr, None)
        if value is not None:
            serialized[attr] = value
    return serialized


def _common_env_vars() -> list[EnvVar]:
    """Return shared environment variable metadata for ReadAnyDoc tools."""
    return [
        EnvVar(
            name="ANTHROPIC_API_KEY",
            description=(
                "Optional Anthropic API key used by ReadAnyDoc vision passes. "
                "Without it, ReadAnyDoc falls back to the local PDF text layer "
                "and includes a warning in its output."
            ),
            required=False,
        ),
    ]


class ReadAnyDocParseSchema(BaseModel):
    """Input schema for ``ReadAnyDocParseTool``."""

    file_path: str = Field(
        ...,
        description=(
            "Path to the local document to parse "
            "(PDF, scan/image, DOCX, XLSX, or PPTX)."
        ),
    )
    pages: list[int] | None = Field(
        default=None,
        description=(
            "Optional 1-indexed page numbers to parse (for example, [1, 2]). "
            "When omitted, all pages are parsed."
        ),
    )

    @field_validator("pages")
    @classmethod
    def _validate_pages(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError(
                "pages must not be empty; omit pages to parse the full document."
            )
        if any(page < 1 for page in value):
            raise ValueError("Page numbers must be 1-indexed positive integers.")
        return value


class ReadAnyDocExtractSchema(BaseModel):
    """Input schema for ``ReadAnyDocExtractTool``."""

    file_path: str = Field(
        ...,
        description=(
            "Path to the local document to extract fields from "
            "(PDF, scan/image, DOCX, XLSX, or PPTX)."
        ),
    )
    fields: dict[str, str] = Field(
        ...,
        description=(
            "Mapping of field names to plain-English descriptions of what each "
            "field means in the document (for example, "
            "{'invoice_total': 'Total amount due including tax'})."
        ),
    )
    instructions: str | None = Field(
        default=None,
        description="Optional system instructions guiding how fields are extracted.",
    )

    @field_validator("fields")
    @classmethod
    def _validate_fields(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("fields must contain at least one field mapping.")
        for field_name, field_description in value.items():
            if not field_name or not field_name.strip():
                raise ValueError("Field names in fields must be non-empty strings.")
            if not field_description or not field_description.strip():
                raise ValueError(
                    f"Description for field '{field_name}' must be a non-empty string."
                )
        return value


class _ReadAnyDocBaseTool(BaseTool):
    """Shared configuration and call helpers for ReadAnyDoc CrewAI tools."""

    model: str | None = Field(
        default=None,
        description=(
            "Optional ReadAnyDoc reader model name (for example, 'claude-haiku-5-5'). "
            "Uses ReadAnyDoc's default when None."
        ),
    )
    mode: str = Field(
        default="engine",
        description="ReadAnyDoc pipeline mode: 'engine' (default) or 'model-only'.",
    )
    base_dir: str | None = Field(
        default=None,
        description=(
            "Allowed root directory for document paths. "
            "Defaults to the current working directory."
        ),
    )
    package_dependencies: list[str] = Field(default_factory=lambda: ["readanydoc"])
    env_vars: list[EnvVar] = Field(default_factory=_common_env_vars)

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        if value not in _VALID_MODES:
            raise ValueError(
                f"mode must be one of {sorted(_VALID_MODES)}, not {value!r}."
            )
        return value

    def _build_sdk_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"mode": self.mode}
        if self.model is not None:
            kwargs["model"] = self.model
        return kwargs


class ReadAnyDocParseTool(_ReadAnyDocBaseTool):
    """Parse a local PDF, image scan, DOCX, XLSX, or PPTX into Markdown.

    Uses ``readanydoc.parse`` to preserve tables as Markdown tables and returns
    any parser warnings (such as unread pages or local text-layer fallbacks).
    """

    name: str = "ReadAnyDoc Parse Tool"
    description: str = (
        "Reads a local document (PDF, scan, photo, DOCX, XLSX, or PPTX) and "
        "returns Markdown with tables preserved, along with any parser warnings. "
        "Optionally accepts 1-indexed page numbers via 'pages'."
    )
    args_schema: type[BaseModel] = ReadAnyDocParseSchema

    def _run(self, file_path: str, pages: list[int] | None = None) -> str:
        """Parse a document into Markdown plus any parser warnings."""
        readanydoc = _import_readanydoc()
        resolved_path = _validate_document_path(file_path, base_dir=self.base_dir)

        sdk_kwargs = self._build_sdk_kwargs()
        if pages is not None:
            sdk_kwargs["pages"] = pages

        try:
            result = readanydoc.parse(resolved_path, **sdk_kwargs)
        except Exception as error:  # noqa: BLE001 - wrap SDK/pipeline/provider failures
            return f"Error: Failed to parse document '{file_path}': {error}"

        markdown = getattr(result, "markdown", "") or ""
        warnings = [str(w) for w in (getattr(result, "warnings", None) or [])]
        if not warnings:
            return markdown

        warnings_block = "Warnings:\n" + "\n".join(f"- {w}" for w in warnings)
        if markdown:
            return f"{markdown}\n\n{warnings_block}"
        return warnings_block


class ReadAnyDocExtractTool(_ReadAnyDocBaseTool):
    """Extract structured fields with page and bounding-box citations via ReadAnyDoc."""

    name: str = "ReadAnyDoc Extract Tool"
    description: str = (
        "Extracts structured fields from a local document (PDF, scan, photo, "
        "DOCX, XLSX, or PPTX) given a mapping of field names to descriptions, "
        "and returns JSON with each extracted value and its page/box citations."
    )
    args_schema: type[BaseModel] = ReadAnyDocExtractSchema

    def _run(
        self,
        file_path: str,
        fields: dict[str, str],
        instructions: str | None = None,
    ) -> str:
        """Extract requested fields and return JSON containing data and citations."""
        readanydoc = _import_readanydoc()
        resolved_path = _validate_document_path(file_path, base_dir=self.base_dir)

        json_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                field_name: {"type": "string", "description": field_description}
                for field_name, field_description in fields.items()
            },
            "required": list(fields),
        }

        sdk_kwargs = self._build_sdk_kwargs()
        sdk_kwargs["citations"] = True
        if instructions is not None:
            sdk_kwargs["instructions"] = instructions

        try:
            result = readanydoc.extract(resolved_path, json_schema, **sdk_kwargs)
        except Exception as error:  # noqa: BLE001 - wrap SDK/pipeline/provider failures
            return f"Error: Failed to extract fields from '{file_path}': {error}"

        raw_data = getattr(result, "data", {})
        if hasattr(raw_data, "model_dump"):
            data = raw_data.model_dump()
        else:
            data = raw_data

        raw_citations = getattr(result, "citations", None) or {}
        serialized_citations = {
            field_path: [_serialize_citation(c) for c in cites]
            for field_path, cites in raw_citations.items()
        }

        payload: dict[str, Any] = {
            "data": data,
            "citations": serialized_citations,
        }
        warnings = [str(w) for w in (getattr(result, "warnings", None) or [])]
        if warnings:
            payload["warnings"] = warnings

        return json.dumps(payload, indent=2, default=str)
