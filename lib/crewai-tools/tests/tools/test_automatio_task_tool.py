"""Tests for AutomatioTaskTool. No request leaves the machine."""

import asyncio
from typing import Any
from unittest.mock import patch

from crewai_tools import AutomatioTaskTool
from crewai_tools.tools.automatio_task_tool import automatio_task_tool as module
import pytest
import requests


class FakeApi:
    """Answers requests from a list and records what was sent."""

    def __init__(self, *replies: tuple[int, Any] | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        self.calls.append({"method": method, "url": url, **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        response = requests.Response()
        response.status_code, body = reply
        response.json = lambda: body  # type: ignore[method-assign]
        return response


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A clock that only moves when the tool sleeps."""
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        module.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)
    )
    monkeypatch.setenv("AUTOMATIO_API_KEY", "aut_FAKE")
    return now


def run(api: FakeApi, **options: Any) -> str:
    with patch.object(module.requests, "request", api):
        return AutomatioTaskTool(**options).run(goal="Compare three products")


STARTED = (202, {"jobId": "a/b", "status": "running"})
RUNNING = (200, {"jobId": "a/b", "status": "running"})


def test_waits_for_the_answer() -> None:
    api = FakeApi(STARTED, RUNNING, (200, {"status": "completed", "result": "Done"}))
    assert run(api) == "Done"
    start = api.calls[0]
    assert start["json"]["goal"] == "Compare three products"
    assert start["headers"] == {"Authorization": "Bearer aut_FAKE"}
    assert start["allow_redirects"] is False
    assert api.calls[1]["url"].endswith("/api/v1/agent/a%2Fb")


def test_a_repeated_start_keeps_its_idempotency_key() -> None:
    api = FakeApi(
        requests.ConnectionError("reset"),
        (503, {}),
        STARTED,
        (200, {"status": "completed", "result": "Done"}),
    )
    assert run(api) == "Done"
    assert len({call["json"]["idempotencyKey"] for call in api.calls[:3]}) == 1


def test_two_runs_use_two_keys() -> None:
    done = (200, {"status": "completed", "result": "Done"})
    api = FakeApi(STARTED, done, STARTED, done)
    run(api)
    run(api)
    assert api.calls[0]["json"] != api.calls[2]["json"]


def test_a_refusal_is_not_repeated_and_says_what_fixes_it() -> None:
    api = FakeApi((403, {"error": "No agent scope", "remedy": {"action": "Add it."}}))
    assert run(api) == "Error: No agent scope. Add it."
    assert len(api.calls) == 1


@pytest.mark.parametrize("body", [{}, [], {"error": {"nested": 1}, "remedy": "x"}])
def test_a_refusal_in_an_unknown_shape(body: Any) -> None:
    assert run(FakeApi((400, body))) == "Error: Automatio answered with 400."


def test_gives_up_when_the_api_stays_down() -> None:
    api = FakeApi(*[requests.Timeout("slow")] * module.MAX_TRIES)
    assert run(api) == "Error: Automatio could not be reached (Timeout)."


def test_returns_the_task_id_when_the_time_is_up() -> None:
    api = FakeApi(STARTED, RUNNING, RUNNING, RUNNING)
    assert run(api, max_wait_seconds=12) == (
        "The task still runs after 12 seconds. Its ID is a/b."
    )


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_an_unfinished_task_is_an_error(status: str) -> None:
    api = FakeApi(STARTED, (200, {"status": status, "result": None}))
    assert run(api) == f"Error: the task ended as {status}."


def test_a_question_is_passed_on() -> None:
    api = FakeApi(STARTED, (200, {"status": "awaiting_input", "result": "Which one?"}))
    assert run(api).endswith("Which one?")


def test_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOMATIO_API_KEY")
    assert run(FakeApi()) == "Error: AUTOMATIO_API_KEY is not set."


def test_the_key_is_not_in_the_tool_s_dump_or_repr() -> None:
    tool = AutomatioTaskTool(api_key="aut_FAKE_secret")
    assert "aut_FAKE_secret" not in repr(tool) + str(tool.model_dump())


def test_async() -> None:
    api = FakeApi(STARTED, (200, {"status": "completed", "result": "Done"}))
    with patch.object(module.requests, "request", api):
        assert asyncio.run(AutomatioTaskTool().arun(goal="x")) == "Done"
