"""Regression tests for XMLLoader parsing BOM-prefixed XML bodies."""

from __future__ import annotations

from crewai_tools.rag.loaders.xml_loader import XMLLoader


def test_parse_xml_accepts_bom_prefixed_body_from_url():
    loader = XMLLoader()

    result = loader._parse_xml(
        "\ufeff<root><a>x</a></root>", "https://example.com/x.xml"
    )

    assert result.metadata["format"] == "xml"
    assert result.metadata["root_tag"] == "root"
    assert "x" in result.content
