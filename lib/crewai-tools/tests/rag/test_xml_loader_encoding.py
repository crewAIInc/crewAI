"""Regression tests for XMLLoader handling non-UTF-8 encoded XML files."""

from __future__ import annotations

from pathlib import Path

import pytest

from crewai_tools.rag.loaders.xml_loader import XMLLoader
from crewai_tools.rag.source_content import SourceContent


@pytest.fixture()
def gbk_xml(tmp_path: Path) -> Path:
    p = tmp_path / "gbk.xml"
    p.write_bytes(
        '<?xml version="1.0" encoding="GBK"?>\n'
        "<root><name>中文测试</name></root>".encode("gbk")
    )
    return p


@pytest.fixture()
def utf8_xml(tmp_path: Path) -> Path:
    p = tmp_path / "utf8.xml"
    p.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<root><name>hello</name></root>",
        encoding="utf-8",
    )
    return p


@pytest.fixture()
def no_decl_xml(tmp_path: Path) -> Path:
    p = tmp_path / "no_decl.xml"
    p.write_text("<root><name>plain</name></root>", encoding="utf-8")
    return p


def test_load_gbk_encoded_xml(gbk_xml: Path) -> None:
    loader = XMLLoader()
    result = loader.load(SourceContent(str(gbk_xml)))
    assert "中文测试" in result.content
    assert result.metadata["root_tag"] == "root"


def test_load_utf8_encoded_xml(utf8_xml: Path) -> None:
    loader = XMLLoader()
    result = loader.load(SourceContent(str(utf8_xml)))
    assert "hello" in result.content
    assert result.metadata["root_tag"] == "root"


def test_load_xml_without_declaration_defaults_to_utf8(no_decl_xml: Path) -> None:
    loader = XMLLoader()
    result = loader.load(SourceContent(str(no_decl_xml)))
    assert "plain" in result.content
    assert result.metadata["root_tag"] == "root"
