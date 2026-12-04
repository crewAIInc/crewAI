"""Behavior tests for JevScoreTool.

The tool runs against the real ``typesafe-sdk`` client over an in-memory HTTP
transport: real SDK questions, responses and errors, no network and no API key.
"""

import json
from typing import Any

from crewai.tools import ToolFailure
from crewai_tools.tools.jev_score_tool.jev_score_tool import JevScoreTool
import pytest


typesafe_sdk = pytest.importorskip("typesafe_sdk", reason="crewai-tools[typesafe-sdk]")
httpx2 = pytest.importorskip("httpx2")

QUESTION = "  How urgent is\n this message? "
CRITERIA = ["Can wait", " Needs attention this week\n", "Needs attention today"]
ARGS = {"state": "The database is down.", "question": QUESTION, "criteria": CRITERIA}
ANSWER = {
    "type": "score",
    "score": 1.7,
    "confidence": 0.0413,
    "legend": {"0": "Can wait", "1": "Needs attention this week", "2": "Today"},
    "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8},
}
USAGE = {"input_tokens": 42, "output_tokens": None}


def api_response(answers: dict[str, Any], *, request_id: str | None = "req_1") -> Any:
    """Build the HTTP response the TypeSafe API would send."""
    return httpx2.Response(
        200,
        headers={"x-typesafe-request-id": request_id} if request_id else {},
        json={"model": "jev-2026-09", "usage": USAGE, "answers": answers},
    )


class FakeApi:
    """Stands in for the TypeSafe API and records the request bodies it gets."""

    def __init__(self, reply: Any = None) -> None:
        self.reply = api_response({"score": ANSWER}) if reply is None else reply
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: Any) -> Any:
        self.requests.append(json.loads(request.content))
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


def tool_for(api: FakeApi, **kwargs: Any) -> JevScoreTool:
    """Build a tool around a real SDK client wired to a FakeApi."""
    client = typesafe_sdk.TypeSafeClient(
        api_key="test-key",
        model="jev-client-default",
        transport=httpx2.MockTransport(api),
        retry=typesafe_sdk.RetryPolicy(max_retries=0),
        compression=False,
    )
    return JevScoreTool(client=client, **kwargs)


@pytest.mark.parametrize(
    "invalid",
    [
        {"question": " \n"},
        {"criteria": ["Can wait", " "]},
        {"criteria": ["Can wait", None]},
        {"criteria": "Can wait"},
    ],
    ids=["blank question", "blank level", "missing level", "levels not a list"],
)
def test_run_rejects_invalid_input_without_calling_typesafe(
    invalid: dict[str, Any],
) -> None:
    api = FakeApi()

    with pytest.raises(ValueError, match="Jev Score Tool"):
        tool_for(api).run(**{**ARGS, **invalid})

    assert api.requests == []


def test_no_levels_is_rejected_by_the_sdk_before_any_request() -> None:
    api = FakeApi()

    result = tool_for(api).run(**{**ARGS, "criteria": []})

    assert isinstance(result, ToolFailure)
    assert result.message.startswith("Jev score failed: ")
    assert api.requests == []


def test_returns_the_score_answer_and_request_metadata() -> None:
    tool = tool_for(FakeApi())

    result = tool.run(**ARGS)

    # Every value is the SDK's own: the score is not rounded, thresholded or
    # turned into a pass/fail flag.
    assert result == {
        "score": 1.7,
        "confidence": 0.0413,
        "probabilities": {0: 0.1, 1: 0.1, 2: 0.8},
        "legend": {0: "Can wait", 1: "Needs attention this week", 2: "Today"},
        "model": "jev-2026-09",
        "usage": USAGE,
        "request_id": "req_1",
    }
    assert json.loads(tool.format_output_for_agent(result)) == json.loads(
        json.dumps(result)
    )  # JSON for agents


def test_reports_the_answer_as_given_when_there_is_no_request_id() -> None:
    answer = {**ANSWER, "score": 0.0, "probabilities": {"0": 1.0}}
    tool = tool_for(FakeApi(api_response({"score": answer}, request_id=None)))

    result = tool.run(**ARGS)

    assert (result["score"], result["probabilities"]) == (0.0, {0: 1.0})
    assert result["request_id"] is None


@pytest.mark.parametrize(
    "state",
    [
        {"ticket": {"id": 7, "tags": ["vip"]}, "account": None},
        ["a", {"b": [1, None]}],
    ],
    ids=["object", "array"],
)
def test_sends_one_score_question_with_state_and_ordered_levels_unchanged(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An injected client keeps its own default model, whatever the environment says.
    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", "jev-from-env")
    api = FakeApi()

    tool_for(api).run(**{**ARGS, "state": state})

    question = {"type": "score", "instructions": QUESTION, "criteria": CRITERIA}
    assert api.requests == [
        {
            "model": "jev-client-default",  # no tool model: the client's own applies
            "state": state,
            "questions": {"score": question},
        }
    ]


def test_injected_client_gets_the_configured_model_and_stays_open() -> None:
    api = FakeApi()
    tool = tool_for(api, model="jev-preview")

    result = tool.run(**ARGS)
    # A closed client could not send a second request; one level is still asked.
    tool.run(**{**ARGS, "criteria": ["Only level"]})

    assert result["model"] == "jev-2026-09"  # the model that answered
    assert [request["model"] for request in api.requests] == ["jev-preview"] * 2


@pytest.mark.parametrize(
    ("reply", "code", "detail"),
    [
        (httpx2.Response(401, json={}), "TypeSafeAuthenticationError", "401"),
        (httpx2.Response(500, json={}), "TypeSafeInternalServerError", "500"),
        (httpx2.ConnectError("no route"), "TypeSafeAPIConnectionError", "no route"),
        (
            api_response({"score": {"type": "score", "score": 1.0}}),
            "TypeSafeAPIResponseValidationError",
            "confidence",
        ),
        (RuntimeError("not wrapped"), "RuntimeError", "not wrapped"),
    ],
    ids=["unauthorized", "server error", "connection", "malformed answer", "unwrapped"],
)
def test_errors_from_the_sdk_call_become_tool_failures(
    reply: Any, code: str, detail: str
) -> None:
    api = FakeApi(reply)

    result = tool_for(api).run(**ARGS)

    assert isinstance(result, ToolFailure)
    assert result.code == code
    assert result.message.startswith("Jev score failed: ")
    assert detail in result.message
    assert len(api.requests) == 1  # the tool does not try again


@pytest.mark.parametrize(
    "answers",
    [{}, {"other": ANSWER}, {"score": {"type": "noul", "noul": 0.9}}],
    ids=["no answers", "answer under another name", "answer of another type"],
)
def test_missing_score_answer_is_a_tool_failure(answers: dict[str, Any]) -> None:
    api = FakeApi(api_response(answers))

    result = tool_for(api).run(**ARGS)

    assert isinstance(result, ToolFailure)
    assert result.code == "missing_score_answer"
    assert len(api.requests) == 1  # the tool does not ask again


def test_interrupts_are_not_turned_into_failures() -> None:
    with pytest.raises(KeyboardInterrupt):
        tool_for(FakeApi(KeyboardInterrupt())).run(**ARGS)


def test_creates_and_closes_its_own_client_from_sdk_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi()
    closed: list[bool] = []

    class RecordingClient(typesafe_sdk.TypeSafeClient):
        def __init__(self) -> None:
            super().__init__(transport=httpx2.MockTransport(api), compression=False)

        def close(self) -> None:
            closed.append(True)
            super().close()

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", "jev-from-env")
    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", RecordingClient)

    result = JevScoreTool().run(**ARGS)
    JevScoreTool(model="jev-preview").run(**ARGS)
    api.reply = httpx2.Response(401, json={"detail": "no"})
    failure = JevScoreTool().run(**ARGS)

    assert result["score"] == 1.7
    assert [r["model"] for r in api.requests[:2]] == ["jev-from-env", "jev-preview"]
    assert isinstance(failure, ToolFailure)
    assert closed == [True, True, True]  # closed after a failed call too
