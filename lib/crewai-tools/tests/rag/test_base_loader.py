from crewai_tools.rag.base_loader import BaseLoader


def test_generate_doc_id_distinguishes_source_content_boundary() -> None:
    """Different (source, content) pairs must not share a doc_id.

    Plain concatenation made ("ab", "c") and ("a", "bc") hash identically,
    so one document could be deduplicated away as the other.
    """
    assert BaseLoader.generate_doc_id("ab", "c") != BaseLoader.generate_doc_id(
        "a", "bc"
    )
    assert BaseLoader.generate_doc_id(
        "https://example.com/a", "bc"
    ) != BaseLoader.generate_doc_id("https://example.com/ab", "c")


def test_generate_doc_id_is_deterministic() -> None:
    assert BaseLoader.generate_doc_id(
        "https://example.com/a", "body"
    ) == BaseLoader.generate_doc_id("https://example.com/a", "body")
    assert BaseLoader.generate_doc_id(
        "https://example.com/a", "body"
    ) != BaseLoader.generate_doc_id("https://example.com/a", "other")
