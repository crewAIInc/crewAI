"""Exercise notebook URL discovery and parsing without network access."""

from unittest.mock import Mock, patch

from crewai_tools.rag.source_content import SourceContent
import pytest


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
def test_notebook_url_loads_cell_sources(prefix: str) -> None:
    url = "https://example.com/analysis.ipynb?download=1"
    source = SourceContent(url)
    loader = source.data_type.get_loader()
    body = prefix + (
        '{"nbformat":4,"cells":[{"cell_type":"code","source":"1 + 1","outputs":[2]}]}'
    )
    headers = {"Accept": "application/json"}
    with patch(
        "crewai_tools.security.safe_requests.safe_get", return_value=Mock(text=body)
    ) as fetch:
        result = loader.load(source, headers=headers)

    fetch.assert_called_once_with(url, headers=headers, timeout=30)
    assert result.content == "[cell 1: code]\n1 + 1"
    assert result.metadata["code_cells"] == 1
    assert result.source == url
    assert result.doc_id == loader.generate_doc_id(url, result.content)


def test_notebook_url_fetch_failure_is_reported_before_parsing() -> None:
    source = SourceContent("https://example.com/missing.ipynb")
    with (
        patch(
            "crewai_tools.security.safe_requests.safe_get",
            side_effect=ValueError("blocked"),
        ),
        pytest.raises(ValueError, match="Error fetching content from URL.*blocked"),
    ):
        source.data_type.get_loader().load(source)
