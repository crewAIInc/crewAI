"""Unit tests for ReadAnyDocParseTool and ReadAnyDocExtractTool."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from crewai.utilities.pydantic_schema_utils import (
    sanitize_tool_params_for_openai_strict,
)
import crewai_tools
from crewai_tools import ReadAnyDocExtractTool, ReadAnyDocParseTool
from crewai_tools.generate_tool_specs import ToolSpecExtractor
from crewai_tools.tools.readanydoc_tool.readanydoc_tool import (
    ReadAnyDocExtractSchema,
    ReadAnyDocParseSchema,
)
from pydantic import BaseModel
import pytest


def _make_doc(tmp_path: Path, name: str = "sample.pdf") -> Path:
    doc = tmp_path / name
    doc.write_bytes(b"%PDF-1.4\n%fake")
    return doc


def test_parse_tool_returns_markdown_and_forwards_pages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = _make_doc(tmp_path)
    markdown = "# Invoice\n\n| Item | Total |\n| --- | --- |\n| Widget | $10 |"
    mock_parse = MagicMock(return_value=SimpleNamespace(markdown=markdown, warnings=[]))
    fake_sdk = SimpleNamespace(parse=mock_parse)
    monkeypatch.setitem(sys.modules, "readanydoc", fake_sdk)
    monkeypatch.chdir(tmp_path)

    tool = ReadAnyDocParseTool()
    output = tool.run(file_path="sample.pdf", pages=[1, 3])

    assert output == markdown
    mock_parse.assert_called_once_with(str(doc.resolve()), mode="engine", pages=[1, 3])


def test_parse_tool_appends_warnings_and_forwards_model_and_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = _make_doc(tmp_path, "scan.png")
    mock_parse = MagicMock(
        return_value=SimpleNamespace(
            markdown="Scanned page text",
            warnings=[
                "textlayer fallback: ANTHROPIC_API_KEY is not set",
                "page 2: low resolution",
            ],
        )
    )
    monkeypatch.setitem(sys.modules, "readanydoc", SimpleNamespace(parse=mock_parse))

    tool = ReadAnyDocParseTool(
        model="claude-sonnet-5-5",
        mode="model-only",
        base_dir=str(tmp_path),
    )
    output = tool.run(file_path=str(doc))

    assert output == (
        "Scanned page text\n\n"
        "Warnings:\n"
        "- textlayer fallback: ANTHROPIC_API_KEY is not set\n"
        "- page 2: low resolution"
    )
    mock_parse.assert_called_once_with(
        str(doc.resolve()), mode="model-only", model="claude-sonnet-5-5"
    )


def test_parse_tool_returns_warnings_only_when_markdown_is_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = _make_doc(tmp_path)
    mock_parse = MagicMock(
        return_value=SimpleNamespace(markdown="", warnings=["page 1 unreadable"])
    )
    monkeypatch.setitem(sys.modules, "readanydoc", SimpleNamespace(parse=mock_parse))

    tool = ReadAnyDocParseTool(base_dir=str(tmp_path))
    output = tool.run(file_path=str(doc))

    assert output == "Warnings:\n- page 1 unreadable"


def test_extract_tool_returns_json_with_values_and_citations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = _make_doc(tmp_path, "invoice.pdf")
    citation = SimpleNamespace(
        content="INV-2026-0042",
        bbox=SimpleNamespace(left=0.72, top=0.14, width=0.16, height=0.03, page=1),
        confidence="high",
        score=0.97,
    )
    mock_extract = MagicMock(
        return_value=SimpleNamespace(
            data={"invoice_number": "INV-2026-0042", "total": "$1,250.00"},
            citations={"invoice_number": [citation]},
            warnings=["left_out: currency assumed from header"],
        )
    )
    monkeypatch.setitem(
        sys.modules, "readanydoc", SimpleNamespace(extract=mock_extract)
    )

    tool = ReadAnyDocExtractTool(base_dir=str(tmp_path))
    raw_output = tool.run(
        file_path=str(doc),
        fields={
            "invoice_number": "Unique identifier printed on the invoice",
            "total": "Total amount due",
        },
        instructions="Copy numbers verbatim.",
    )
    parsed = json.loads(raw_output)

    assert parsed == {
        "data": {"invoice_number": "INV-2026-0042", "total": "$1,250.00"},
        "citations": {
            "invoice_number": [
                {
                    "content": "INV-2026-0042",
                    "bbox": {
                        "page": 1,
                        "left": 0.72,
                        "top": 0.14,
                        "width": 0.16,
                        "height": 0.03,
                    },
                    "confidence": "high",
                    "score": 0.97,
                }
            ]
        },
        "warnings": ["left_out: currency assumed from header"],
    }

    call_args, call_kwargs = mock_extract.call_args
    assert call_args[0] == str(doc.resolve())
    assert call_args[1] == {
        "type": "object",
        "properties": {
            "invoice_number": {
                "type": "string",
                "description": "Unique identifier printed on the invoice",
            },
            "total": {
                "type": "string",
                "description": "Total amount due",
            },
        },
        "required": ["invoice_number", "total"],
    }
    assert call_kwargs == {
        "mode": "engine",
        "citations": True,
        "instructions": "Copy numbers verbatim.",
    }


def test_extract_tool_serializes_pydantic_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _BBox(BaseModel):
        left: float
        top: float
        width: float
        height: float
        page: int

    class _Citation(BaseModel):
        content: str
        bbox: _BBox | None = None
        confidence: str | None = None
        score: float | None = None

    class _Data(BaseModel):
        vendor: str

    doc = _make_doc(tmp_path)
    mock_extract = MagicMock(
        return_value=SimpleNamespace(
            data=_Data(vendor="Acme Corp"),
            citations={
                "vendor": [
                    _Citation(
                        content="Acme Corp",
                        bbox=_BBox(left=0.1, top=0.2, width=0.3, height=0.05, page=2),
                    )
                ]
            },
            warnings=[],
        )
    )
    monkeypatch.setitem(
        sys.modules, "readanydoc", SimpleNamespace(extract=mock_extract)
    )

    tool = ReadAnyDocExtractTool(base_dir=str(tmp_path))
    parsed = json.loads(tool.run(file_path=str(doc), fields={"vendor": "Vendor name"}))

    assert parsed == {
        "data": {"vendor": "Acme Corp"},
        "citations": {
            "vendor": [
                {
                    "content": "Acme Corp",
                    "bbox": {
                        "left": 0.1,
                        "top": 0.2,
                        "width": 0.3,
                        "height": 0.05,
                        "page": 2,
                    },
                }
            ]
        },
    }


@pytest.mark.parametrize(
    ("tool_cls", "kwargs"),
    [
        (ReadAnyDocParseTool, {"file_path": "invoice.pdf"}),
        (
            ReadAnyDocExtractTool,
            {"file_path": "invoice.pdf", "fields": {"total": "Amount due"}},
        ),
    ],
)
def test_missing_sdk_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch, tool_cls: type, kwargs: dict[str, object]
) -> None:
    monkeypatch.setitem(sys.modules, "readanydoc", None)

    tool = tool_cls()
    with pytest.raises(ImportError, match=r"crewai-tools\[readanydoc\]"):
        tool.run(**kwargs)


def test_path_validation_blocks_traversal_and_missing_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"secret")
    subdir = allowed / "folder"
    subdir.mkdir()

    fake_sdk = SimpleNamespace(parse=MagicMock(), extract=MagicMock())
    monkeypatch.setitem(sys.modules, "readanydoc", fake_sdk)

    parse_tool = ReadAnyDocParseTool(base_dir=str(allowed))
    extract_tool = ReadAnyDocExtractTool(base_dir=str(allowed))

    with pytest.raises(ValueError, match="outside the allowed directory"):
        parse_tool.run(file_path="../secret.pdf")

    with pytest.raises(ValueError, match="outside the allowed directory"):
        extract_tool.run(file_path="../secret.pdf", fields={"total": "Amount due"})

    with pytest.raises(FileNotFoundError, match="Document not found"):
        parse_tool.run(file_path="missing.pdf")

    with pytest.raises(ValueError, match="Path is not a file"):
        parse_tool.run(file_path="folder")

    with pytest.raises(ValueError, match="file_path must not be empty"):
        parse_tool.run(file_path="   ")

    fake_sdk.parse.assert_not_called()
    fake_sdk.extract.assert_not_called()


def test_schema_and_mode_validation() -> None:
    with pytest.raises(ValueError, match="pages must not be empty"):
        ReadAnyDocParseSchema(file_path="doc.pdf", pages=[])

    with pytest.raises(ValueError, match="1-indexed positive integers"):
        ReadAnyDocParseSchema(file_path="doc.pdf", pages=[0])

    with pytest.raises(ValueError, match="at least one field mapping"):
        ReadAnyDocExtractSchema(file_path="doc.pdf", fields={})

    with pytest.raises(ValueError, match="non-empty strings"):
        ReadAnyDocExtractSchema(file_path="doc.pdf", fields={" ": "Blank name"})

    with pytest.raises(ValueError, match="must be a non-empty string"):
        ReadAnyDocExtractSchema(file_path="doc.pdf", fields={"total": "   "})

    with pytest.raises(ValueError, match="mode must be one of"):
        ReadAnyDocParseTool(mode="invalid-mode")


def test_sdk_runtime_errors_return_meaningful_error_messages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = _make_doc(tmp_path)
    fake_sdk = SimpleNamespace(
        parse=MagicMock(side_effect=RuntimeError("ANTHROPIC_API_KEY missing")),
        extract=MagicMock(side_effect=TimeoutError("PipelineTimeout after 30s")),
    )
    monkeypatch.setitem(sys.modules, "readanydoc", fake_sdk)

    parse_result = ReadAnyDocParseTool(base_dir=str(tmp_path)).run(file_path=str(doc))
    extract_result = ReadAnyDocExtractTool(base_dir=str(tmp_path)).run(
        file_path=str(doc), fields={"total": "Total"}
    )

    assert "Error: Failed to parse document" in parse_result
    assert "ANTHROPIC_API_KEY missing" in parse_result
    assert "Error: Failed to extract fields" in extract_result
    assert "PipelineTimeout after 30s" in extract_result


def test_exports_specs_pyproject_and_strict_schemas() -> None:
    for cls in (ReadAnyDocParseTool, ReadAnyDocExtractTool):
        assert getattr(crewai_tools.tools, cls.__name__) is cls
        assert cls.__name__ in crewai_tools.__all__
        assert cls.__name__ in crewai_tools.tools.__all__

        extractor = ToolSpecExtractor()
        extractor.extract_tool_info(cls)
        (spec,) = extractor.tools_spec
        assert spec["package_dependencies"] == ["readanydoc"]
        (env_var,) = spec["env_vars"]
        assert (env_var["name"], env_var["required"]) == ("ANTHROPIC_API_KEY", False)

        schema = cls.model_fields["args_schema"].default.model_json_schema()
        assert '"items": {}' not in json.dumps(
            sanitize_tool_params_for_openai_strict(schema)
        )

    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    assert re.search(
        r'^readanydoc\s*=\s*\[\s*"readanydoc>=0\.4\.13',
        pyproject_text,
        re.MULTILINE,
    )
