"""Regression tests for XMLLoader honoring the XML encoding declaration."""

from __future__ import annotations

from pathlib import Path

from crewai_tools.rag.loaders.xml_loader import XMLLoader
from crewai_tools.rag.source_content import SourceContent
import pytest


def _load(tmp_path: Path, name: str, data: bytes):
    path = tmp_path / name
    path.write_bytes(data)
    return XMLLoader().load(SourceContent(str(path)))


def test_gbk_declared_xml_file_loads(tmp_path):
    data = (
        '<?xml version="1.0" encoding="GBK"?>\n'
        "<root><name>中文测试</name><city>北京</city></root>"
    ).encode("gbk")

    result = _load(tmp_path, "gbk.xml", data)

    assert result.metadata["root_tag"] == "root"
    assert "中文测试" in result.content
    assert "北京" in result.content
    assert "parse_error" not in result.metadata


def test_utf8_declared_xml_file_still_loads(tmp_path):
    data = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<root><name>中文测试</name></root>"
    ).encode("utf-8")

    result = _load(tmp_path, "utf8.xml", data)

    assert result.metadata["root_tag"] == "root"
    assert "中文测试" in result.content


def test_utf8_xml_without_declaration_still_loads(tmp_path):
    data = "<root><name>中文测试</name></root>".encode("utf-8")

    result = _load(tmp_path, "plain.xml", data)

    assert "中文测试" in result.content


def test_shift_jis_declared_xml_file_loads(tmp_path):
    data = (
        '<?xml version="1.0" encoding="Shift_JIS"?>\n'
        "<root><name>日本語テスト</name></root>"
    ).encode("shift_jis")

    result = _load(tmp_path, "sjis.xml", data)

    assert "日本語テスト" in result.content


def test_exotic_declared_encoding_is_not_used(tmp_path):
    # A hostile declaration must not reach bytes.decode() unchecked:
    # utf-7 is not a legitimate XML encoding label here, so the loader
    # surfaces the original decode error instead of silently decoding.
    data = (
        '<?xml version="1.0" encoding="utf-7"?>\n'
        "<root><name>中文测试</name></root>"
    ).encode("gbk")

    with pytest.raises(UnicodeDecodeError):
        _load(tmp_path, "exotic.xml", data)
