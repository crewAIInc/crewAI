from unittest.mock import patch

import pytest

from crewai_tools import SerpentSearchTool


def test_search(monkeypatch):
    monkeypatch.setenv("SERPENT_API_KEY", "test-only-key")
    tool = SerpentSearchTool()
    assert "test-only-key" not in repr(tool)
    with patch("requests.get") as get:
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"results": {"organic": [
            None, {"title": "Guide", "url": "https://example.org"}, {"title": "More"}
        ]}}
        assert tool.run(query="rail passes", country="de", limit=1) == [
            {"title": "Guide", "url": "https://example.org", "snippet": ""}
        ]
        assert get.call_args.kwargs["headers"]["X-API-Key"] == "test-only-key"
        assert get.call_args.kwargs["params"]["country"] == "de"
        get.return_value.status_code = 200
        get.return_value.json.return_value = {"results": {"organic": []}}
        assert tool.run(query="empty") == []
        get.return_value.json.return_value = {"success": False}
        with pytest.raises(ValueError):
            tool.run(query="error")


def test_missing_key(monkeypatch):
    monkeypatch.delenv("SERPENT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SERPENT_API_KEY"):
        SerpentSearchTool().run(query="rail passes")


def test_redirect_and_http_error(monkeypatch):
    monkeypatch.setenv("SERPENT_API_KEY", "test-only-key")
    tool = SerpentSearchTool()
    with patch("requests.get") as get:
        get.return_value.status_code = 302
        get.return_value.json.return_value = {"results": []}
        with pytest.raises(ValueError):
            tool.run(query='rail')
        assert get.call_args.kwargs["allow_redirects"] is False
        get.return_value.raise_for_status.side_effect = RuntimeError("request failed")
        with pytest.raises(RuntimeError):
            tool.run(query='rail')
