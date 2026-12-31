"""The Serply search tools must separate the query string with ``?``.

``urllib.parse.urlencode`` returns a bare query string (``num=10&gl=US&...``)
with no leading ``?``. The four Serply tools concatenate it directly onto a
path that already ends in ``/``, so the first parameter becomes part of the
path instead of the query. These tests pin that the request URL keeps the
query in the query string.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from crewai_tools.tools.serply_api_tool.serply_job_search_tool import (
    SerplyJobSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_news_search_tool import (
    SerplyNewsSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_scholar_search_tool import (
    SerplyScholarSearchTool,
)
from crewai_tools.tools.serply_api_tool.serply_web_search_tool import (
    SerplyWebSearchTool,
)
import pytest


def _capture_url(monkeypatch: pytest.MonkeyPatch, module: str) -> MagicMock:
    response = MagicMock()
    response.json.return_value = {}
    request_mock = MagicMock(return_value=response)
    monkeypatch.setattr(f"{module}.requests.request", request_mock)
    return request_mock


def test_web_search_puts_query_after_question_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_mock = _capture_url(
        monkeypatch,
        "crewai_tools.tools.serply_api_tool.serply_web_search_tool",
    )
    tool = SerplyWebSearchTool.model_construct(
        headers={},
        search_url="https://api.example.test/v1/search/",
        query_payload={},
    )
    tool._run(search_query="deep learning")

    assert request_mock.call_args.args[1] == (
        "https://api.example.test/v1/search/?q=deep+learning"
    )


def test_web_search_does_not_leak_query_onto_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_mock = _capture_url(
        monkeypatch,
        "crewai_tools.tools.serply_api_tool.serply_web_search_tool",
    )
    tool = SerplyWebSearchTool.model_construct(
        headers={},
        search_url="https://api.example.test/v1/search/",
        query_payload={"num": 5},
    )
    tool._run(search_query="first query")

    assert tool.query_payload == {"num": 5}

    # A later run without a query must not re-send the previous search.
    tool._run()
    assert request_mock.call_args.args[1] == (
        "https://api.example.test/v1/search/?num=5"
    )


def test_web_search_stores_hl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERPLY_API_KEY", "test-key")
    tool = SerplyWebSearchTool(hl="fr")

    assert tool.hl == "fr"
    assert tool.query_payload == {"num": 10, "gl": "US", "hl": "fr"}


def test_job_search_puts_query_after_question_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_mock = _capture_url(
        monkeypatch,
        "crewai_tools.tools.serply_api_tool.serply_job_search_tool",
    )
    tool = SerplyJobSearchTool.model_construct(
        headers={},
        request_url="https://api.example.test/v1/job/search/",
    )
    tool._run(search_query="backend engineer")

    assert request_mock.call_args.args[1] == (
        "https://api.example.test/v1/job/search/?q=backend+engineer"
    )


def test_news_search_puts_query_after_question_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_mock = _capture_url(
        monkeypatch,
        "crewai_tools.tools.serply_api_tool.serply_news_search_tool",
    )
    tool = SerplyNewsSearchTool.model_construct(
        headers={},
        search_url="https://api.example.test/v1/news/",
    )
    tool._run(search_query="climate")

    assert request_mock.call_args.args[1] == (
        "https://api.example.test/v1/news/?q=climate"
    )


def test_scholar_search_puts_query_after_question_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_mock = _capture_url(
        monkeypatch,
        "crewai_tools.tools.serply_api_tool.serply_scholar_search_tool",
    )
    tool = SerplyScholarSearchTool.model_construct(
        headers={},
        search_url="https://api.example.test/v1/scholar/",
        hl="us",
    )
    tool._run(search_query="graph neural networks")

    assert request_mock.call_args.args[1] == (
        "https://api.example.test/v1/scholar/?hl=us&q=graph+neural+networks"
    )
