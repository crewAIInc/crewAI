from unittest.mock import Mock, patch

from crewai_tools.rag.loaders.utils import load_from_url


def test_load_from_url_honors_timeout_kwarg() -> None:
    response = Mock(status_code=200, text="body")
    with patch(
        "crewai_tools.security.safe_requests.safe_get", return_value=response
    ) as fetch:
        assert load_from_url("https://example.com/x", {"timeout": 5}) == "body"

    assert fetch.call_args.kwargs["timeout"] == 5


def test_load_from_url_defaults_to_30_second_timeout() -> None:
    response = Mock(status_code=200, text="body")
    with patch(
        "crewai_tools.security.safe_requests.safe_get", return_value=response
    ) as fetch:
        assert load_from_url("https://example.com/x", {}) == "body"

    assert fetch.call_args.kwargs["timeout"] == 30
