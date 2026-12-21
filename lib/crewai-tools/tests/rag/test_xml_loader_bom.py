"""Regression tests for XMLLoader parsing BOM-prefixed XML bodies and DTD refusal."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from crewai_tools.rag.loaders.xml_loader import XMLLoader
from crewai_tools.rag.source_content import SourceContent

_NESTED_ENTITY_XML = (
    '<!DOCTYPE lolz [<!ENTITY a "aaaaaaaaaa">'
    '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
    "<root>&b;</root>"
)


def test_parse_xml_accepts_bom_prefixed_body_from_url():
    loader = XMLLoader()

    result = loader._parse_xml(
        "\ufeff<root><a>x</a></root>", "https://example.com/x.xml"
    )

    assert result.metadata["format"] == "xml"
    assert result.metadata["root_tag"] == "root"
    assert "x" in result.content


def test_load_refuses_internal_dtd_entity_expansion():
    loader = XMLLoader()

    for payload in (_NESTED_ENTITY_XML, f"\ufeff{_NESTED_ENTITY_XML}"):
        result = loader.load(SourceContent(payload))

        assert result.metadata["format"] == "xml"
        assert "parse_error" in result.metadata
        assert "root_tag" not in result.metadata
        assert "a" * 100 not in result.content


def test_load_refuses_external_dtd_file_and_url(tmp_path: Path):
    loader = XMLLoader()

    external_dtd_xml = '<!DOCTYPE d SYSTEM "http://example.invalid/x.dtd"><d>ok</d>'
    inline_res = loader.load(SourceContent(external_dtd_xml))
    assert "parse_error" in inline_res.metadata
    assert "root_tag" not in inline_res.metadata

    evil_file = tmp_path / "evil.xml"
    evil_file.write_text(_NESTED_ENTITY_XML, encoding="utf-8")

    file_res = loader.load(SourceContent(str(evil_file)))
    assert "parse_error" in file_res.metadata
    assert "root_tag" not in file_res.metadata
    assert "a" * 100 not in file_res.content

    direct_parse_res = loader._parse_xml("path", str(evil_file))
    assert "parse_error" in direct_parse_res.metadata
    assert "root_tag" not in direct_parse_res.metadata

    url_xml = '<?xml version="1.0"?>\n' + _NESTED_ENTITY_XML
    with patch(
        "crewai_tools.rag.loaders.xml_loader.load_from_url", return_value=url_xml
    ):
        url_res = loader.load(SourceContent("https://example.com/evil.xml"))
    assert "parse_error" in url_res.metadata
    assert "root_tag" not in url_res.metadata
    assert "a" * 100 not in url_res.content


def test_valid_xml_with_predefined_entities_still_loads(tmp_path: Path):
    loader = XMLLoader()
    xml_file = tmp_path / "valid.xml"
    xml_file.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        "<root><msg>A &amp; B &lt; C &#65;</msg></root>",
        encoding="utf-8",
    )

    res = loader.load(SourceContent(str(xml_file)))
    assert res.metadata == {"format": "xml", "root_tag": "root"}
    assert "A & B < C A" in res.content
