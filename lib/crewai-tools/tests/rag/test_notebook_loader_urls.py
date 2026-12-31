"""Exercise notebook URL discovery and parsing without network access."""

from unittest.mock import Mock, patch

from crewai_tools.rag.source_content import SourceContent
import pytest
import requests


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


def test_http_error_is_not_parsed_as_a_notebook() -> None:
    source = SourceContent("https://example.com/deleted.ipynb")
    response = requests.Response()
    response.status_code = 404
    response.url = source.source
    with (
        patch("crewai_tools.security.safe_requests._raw_get", return_value=response),
        pytest.raises(ValueError, match="Error fetching content from URL.*404"),
    ):
        source.data_type.get_loader().load(source)


def test_notebook_url_is_validated_before_request() -> None:
    source = SourceContent("http://127.0.0.1/private.ipynb")
    with (
        patch("crewai_tools.security.safe_requests._raw_get") as request,
        pytest.raises(ValueError, match="private/reserved IP"),
    ):
        source.data_type.get_loader().load(source)
    request.assert_not_called()
