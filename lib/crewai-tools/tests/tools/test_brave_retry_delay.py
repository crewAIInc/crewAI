from __future__ import annotations

import math

from crewai_tools.tools.brave_search_tool.base import _retry_delay
from crewai_tools.tools.brave_search_tool.brave_web_tool import BraveWebSearchTool
import pytest
import requests


def _make_response(
    status_code: int = 429,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = "https://api.search.brave.com/res/v1/web/search"
    resp.encoding = "utf-8"
    resp._content = body
    if headers:
        resp.headers.update(headers)
    return resp


@pytest.mark.parametrize(
    "retry_after",
    ["inf", "-inf", "nan", "Infinity", "+inf", "-Infinity", "NaN"],
)
@pytest.mark.parametrize("attempt", [0, 1])
def test_retry_delay_ignores_non_finite_retry_after(
    retry_after: str, attempt: int
) -> None:
    resp = _make_response(headers={"Retry-After": retry_after})
    delay = _retry_delay(resp, attempt)
    assert math.isfinite(delay)
    assert delay == float(2**attempt)


@pytest.mark.parametrize(
    ("headers", "attempt", "expected"),
    [
        ({"Retry-After": "2"}, 0, 2.0),
        ({"Retry-After": "0.5"}, 1, 0.5),
        ({"Retry-After": "-3"}, 1, 0.0),
        ({"Retry-After": "invalid"}, 0, 1.0),
        ({"Retry-After": "invalid"}, 2, 4.0),
        (None, 0, 1.0),
        (None, 2, 4.0),
    ],
)
def test_retry_delay_preserves_valid_finite_and_invalid_values(
    headers: dict[str, str] | None, attempt: int, expected: float
) -> None:
    resp = _make_response(headers=headers)
    assert _retry_delay(resp, attempt) == expected


@pytest.mark.parametrize("retry_after", ["inf", "nan"])
def test_make_request_falls_back_to_backoff_on_non_finite_retry_after(
    monkeypatch: pytest.MonkeyPatch, retry_after: str
) -> None:
    tool = BraveWebSearchTool(api_key="test-key", requests_per_second=0)

    responses = iter(
        [
            _make_response(
                status_code=429,
                headers={"Retry-After": retry_after},
                body=b'{"error": {"code": "RATE_LIMITED"}}',
            ),
            _make_response(
                status_code=200,
                body=b'{"web": {"results": []}}',
            ),
        ]
    )
    sleep_calls: list[float] = []

    def fake_get(*_args: object, **_kwargs: object) -> requests.Response:
        return next(responses)

    monkeypatch.setattr(
        "crewai_tools.tools.brave_search_tool.base.requests.get",
        fake_get,
    )
    monkeypatch.setattr(
        "crewai_tools.tools.brave_search_tool.base.time.sleep",
        sleep_calls.append,
    )

    result = tool._make_request({"q": "crewai"})

    assert result == {"web": {"results": []}}
    assert sleep_calls == [1.0]
