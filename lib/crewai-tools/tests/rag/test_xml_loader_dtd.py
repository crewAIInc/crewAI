"""Regression tests: XMLLoader must not expand DTD entities."""

from __future__ import annotations

from crewai_tools.rag.loaders.xml_loader import XMLLoader
from crewai_tools.rag.source_content import SourceContent


def test_internal_entities_are_not_expanded():
    xml = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE r [<!ENTITY a "xxxxxxxxxx">'
        '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
        "<root>&b;</root>"
    )

    result = XMLLoader().load(SourceContent(xml))

    assert "parse_error" in result.metadata
    assert "x" * 100 not in result.content


def test_plain_xml_still_parses():
    result = XMLLoader().load(SourceContent("<root><a>hello</a></root>"))

    assert result.metadata["root_tag"] == "root"
    assert "hello" in result.content


def test_doctype_mentioned_in_comment_still_parses():
    xml = "<!-- <!DOCTYPE r [<!ENTITY a 'x'>]> --><root><a>hello</a></root>"

    result = XMLLoader().load(SourceContent(xml))

    assert result.metadata["root_tag"] == "root"
    assert "hello" in result.content
