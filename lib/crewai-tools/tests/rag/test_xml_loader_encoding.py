"""XMLLoader reads a file in the encoding its XML declaration names."""

from pathlib import Path

from crewai_tools.rag.loaders.xml_loader import XMLLoader
from crewai_tools.rag.source_content import SourceContent


def test_load_xml_file_uses_declared_gbk_encoding(tmp_path: Path) -> None:
    path = tmp_path / "sample.xml"
    path.write_bytes(
        '<?xml version="1.0" encoding="GBK"?><root>中文</root>'.encode("gbk")
    )

    result = XMLLoader().load(SourceContent(path))

    assert result.metadata["root_tag"] == "root"
    assert result.content == "中文"


def test_load_xml_file_without_declaration_stays_utf8(tmp_path: Path) -> None:
    path = tmp_path / "sample.xml"
    path.write_text("<root>hello</root>", encoding="utf-8")

    result = XMLLoader().load(SourceContent(path))

    assert result.content == "hello"
