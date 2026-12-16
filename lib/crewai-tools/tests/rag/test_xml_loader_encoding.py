"""Regression tests for XMLLoader decoding files with a declared encoding."""

from __future__ import annotations

from pathlib import Path

from crewai_tools.rag.loaders.xml_loader import XMLLoader
from crewai_tools.rag.source_content import SourceContent


def _write_xml(
    path: Path, body: str, encoding: str, declaration_encoding: str | None = None
) -> Path:
    declared = declaration_encoding or encoding
    content = f'<?xml version="1.0" encoding="{declared}"?>\n{body}'
    path.write_bytes(content.encode(encoding))
    return path


def test_load_file_declaring_gbk_encoding(tmp_path):
    path = _write_xml(tmp_path / "gbk.xml", "<root><name>中文测试</name></root>", "gbk")

    result = XMLLoader().load(SourceContent(str(path)))

    assert result.metadata["format"] == "xml"
    assert result.metadata["root_tag"] == "root"
    assert "中文测试" in result.content


def test_load_file_declaring_utf16_encoding(tmp_path):
    path = _write_xml(
        tmp_path / "utf16.xml",
        "<root><name>hello</name></root>",
        "utf-16",
        declaration_encoding="UTF-16",
    )

    result = XMLLoader().load(SourceContent(str(path)))

    assert result.metadata["root_tag"] == "root"
    assert "hello" in result.content


def test_load_file_with_utf8_bom(tmp_path):
    path = tmp_path / "bom.xml"
    path.write_bytes(b"\xef\xbb\xbf" + b"<root><name>x</name></root>")

    result = XMLLoader().load(SourceContent(str(path)))

    assert result.metadata["root_tag"] == "root"
    assert "x" in result.content


def test_load_file_without_declaration_is_utf8(tmp_path):
    path = tmp_path / "plain.xml"
    path.write_bytes("<root><name>plain</name></root>".encode())

    result = XMLLoader().load(SourceContent(str(path)))

    assert result.metadata["root_tag"] == "root"
    assert "plain" in result.content
