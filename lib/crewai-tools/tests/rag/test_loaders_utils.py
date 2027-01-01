from unittest.mock import MagicMock, patch

from crewai_tools.rag.loaders.utils import load_from_url


def test_load_from_url_honors_timeout_kwarg() -> None:
    response = MagicMock()
    response.text = "ok"
    with patch(
        "crewai_tools.security.safe_requests.safe_get", return_value=response
    ) as safe_get:
        assert load_from_url("https://example.com", {"timeout": 5}) == "ok"
    assert safe_get.call_args.kwargs["timeout"] == 5


def test_load_from_url_default_timeout() -> None:
    response = MagicMock()
    response.text = "ok"
    with patch(
        "crewai_tools.security.safe_requests.safe_get", return_value=response
    ) as safe_get:
        assert load_from_url("https://example.com", {}) == "ok"
    assert safe_get.call_args.kwargs["timeout"] == 30
