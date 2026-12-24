from crewai_tools.rag.source_content import SourceContent
import pytest


@pytest.mark.parametrize(
    "source",
    [
        "https://example.com/page",
        "http://example.com/page",
        "HTTPS://example.com/page",
    ],
)
def test_http_sources_are_urls(source: str) -> None:
    assert SourceContent(source).is_url() is True


@pytest.mark.parametrize(
    "source",
    [
        "file:///etc/passwd",
        "file://host/share/file.txt",
        "ftp://example.com/file.txt",
        "mysql://db.example.com/app",
        "data:text/plain,hello",
        "just some text",
        "/tmp/file.txt",
    ],
)
def test_non_http_sources_are_not_urls(source: str) -> None:
    """Only http(s) sources should take the loaders' URL fetch path."""
    assert SourceContent(source).is_url() is False
