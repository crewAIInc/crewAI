import json
from pathlib import Path

from crewai_tools.rag.base_loader import BaseLoader
from crewai_tools.rag.loaders.text_loader import TextFileLoader
from crewai_tools.rag.source_content import SourceContent


def test_different_source_content_pairs_do_not_share_an_id() -> None:
    assert BaseLoader.generate_doc_id("a", "bc") != BaseLoader.generate_doc_id(
        "ab", "c"
    )


def test_text_files_with_ambiguous_component_boundaries_keep_distinct_ids(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a"
    second = tmp_path / "ab"
    first.write_text("bc", encoding="utf-8")
    second.write_text("c", encoding="utf-8")
    loader = TextFileLoader()
    left = loader.load(SourceContent(first))
    right = loader.load(SourceContent(second))
    assert left.content == "bc" and right.content == "c"
    assert left.doc_id != right.doc_id


def test_document_id_is_stable_and_keeps_missing_component_equivalence() -> None:
    assert BaseLoader.generate_doc_id("a", "bc") == BaseLoader.generate_doc_id(
        "a", "bc"
    )
    assert BaseLoader.generate_doc_id(None, "text") == BaseLoader.generate_doc_id(
        "", "text"
    )
    assert BaseLoader.generate_doc_id("source", None) == BaseLoader.generate_doc_id(
        "source", ""
    )


def test_inline_json_text_does_not_alias_a_source_content_pair() -> None:
    text = json.dumps(["a", "b"])
    assert BaseLoader.generate_doc_id(content=text) != BaseLoader.generate_doc_id(
        "a", "b"
    )
