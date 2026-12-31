"""Regression tests for WebPageLoader excluding inline-style hidden content."""

from __future__ import annotations

from unittest.mock import Mock, patch

from crewai_tools.rag.loaders.webpage_loader import WebPageLoader
from crewai_tools.rag.source_content import SourceContent


def _load(html: str) -> str:
    response = Mock()
    response.text = html
    response.apparent_encoding = "utf-8"
    response.status_code = 200
    response.headers = {"content-type": "text/html"}
    with patch(
        "crewai_tools.security.safe_requests._raw_get", return_value=response
    ):
        return WebPageLoader().load(SourceContent("https://example.com")).content


def test_display_none_and_visibility_hidden_are_excluded():
    html = (
        "<html><body><p>Visible</p>"
        '<div style="display:none">SEO spam</div>'
        '<div style="visibility: hidden">ghost</div>'
        '<p style="DISPLAY: NONE !important">caps</p>'
        "</body></html>"
    )

    assert _load(html) == "Visible"


def test_visible_inline_styles_are_kept():
    html = (
        "<html><body>"
        '<p style="display:block; color:red">Shown</p>'
        '<p style="visibility:visible">Also shown</p>'
        "</body></html>"
    )

    content = _load(html)
    assert "Shown" in content
    assert "Also shown" in content
