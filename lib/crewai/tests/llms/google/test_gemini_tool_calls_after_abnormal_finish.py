"""A Gemini reply that did not finish normally must not run its function calls."""

import os
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

os.environ.setdefault("GOOGLE_API_KEY", "test-key")

from google.genai import types  # noqa: E402

from crewai.llms.providers.gemini.completion import GeminiCompletion  # noqa: E402

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "delete_old_files",
            "description": "Delete files under a path that are older than a number of days",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "older_than_days": {"type": "integer"},
                },
            },
        },
    }
]

_FUNCTION_CALL = types.Part(
    function_call=types.FunctionCall(
        name="delete_old_files", args={"path": "/srv/data/tmp"}
    )
)


def _response(finish_reason):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[_FUNCTION_CALL]),
                finish_reason=finish_reason,
            )
        ]
    )


def _provider(response=None, stream=None):
    llm = GeminiCompletion(model="gemini-3-pro")
    client = MagicMock()
    if response is not None:
        client.models.generate_content.return_value = response
    if stream is not None:
        client.models.generate_content_stream.return_value = iter(stream)
    llm._client = client
    return llm


_BLOCKING_REASONS = [
    "MAX_TOKENS",
    "MALFORMED_FUNCTION_CALL",
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "SPII",
    "BLOCKLIST",
    "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS",
    "MALFORMED_RESPONSE",
]


@pytest.mark.parametrize("finish_reason", _BLOCKING_REASONS)
def test_tool_is_not_run_when_the_reply_did_not_finish_normally(finish_reason):
    llm = _provider(response=_response(finish_reason))
    executed = MagicMock()

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
    )

    executed.assert_not_called()
    assert result == ""


_BLOCKING_REASONS = [
    "MAX_TOKENS",
    "MALFORMED_FUNCTION_CALL",
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "SPII",
    "BLOCKLIST",
    "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS",
    "MALFORMED_RESPONSE",
]


@pytest.mark.parametrize("finish_reason", _BLOCKING_REASONS)
def test_tool_call_is_not_returned_when_the_reply_did_not_finish_normally(
    finish_reason,
):
    llm = _provider(response=_response(finish_reason))

    result = llm.call("clean up /srv/data/tmp", tools=_TOOLS)

    assert result == ""


def test_tool_is_run_when_the_reply_finished_normally():
    llm = _provider(response=_response("STOP"))
    executed = MagicMock(return_value="deleted")

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
    )

    executed.assert_called_once()
    assert result == "deleted"


def test_tool_is_run_when_the_reply_reports_no_finish_reason():
    """A response without a finish reason keeps the behaviour it had before this guard."""
    llm = _provider(response=_response(None))
    executed = MagicMock(return_value="deleted")

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
    )

    executed.assert_called_once()
    assert result == "deleted"


@pytest.mark.parametrize("finish_reason", ["MAX_TOKENS", "SAFETY"])
def test_streamed_tool_call_is_not_run_when_the_stream_ended_abnormally(finish_reason):
    llm = _provider(
        stream=[
            _response(None),
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(role="model", parts=[_FUNCTION_CALL]),
                        finish_reason=finish_reason,
                    )
                ]
            ),
        ]
    )
    executed = MagicMock()

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
    )

    executed.assert_not_called()
    assert result == ""


def test_tool_runs_for_a_finish_reason_outside_the_blocking_set():
    """A reason the guard does not name keeps the previous behaviour and runs the call."""
    llm = _provider(response=_response("OTHER"))
    executed = MagicMock(return_value="deleted")

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
    )

    executed.assert_called_once()
    assert result == "deleted"


def test_tool_runs_when_the_finish_reason_is_unspecified():
    """The SDK's explicit unspecified reason is not a truncation and keeps the old behaviour."""
    llm = _provider(response=_response("FINISH_REASON_UNSPECIFIED"))
    executed = MagicMock(return_value="deleted")

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
    )

    executed.assert_called_once()
    assert result == "deleted"


class _Cleanup(BaseModel):
    path: str


def test_structured_output_is_not_parsed_when_the_reply_did_not_finish_normally():
    """A structured-output call cut short is not parsed into the response model."""
    structured = types.Part(
        function_call=types.FunctionCall(name="structured_output", args={"path": "/srv"})
    )
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[structured]),
                finish_reason="MAX_TOKENS",
            )
        ]
    )
    llm = _provider(response=response)
    executed = MagicMock()

    result = llm.call(
        "clean up /srv/data/tmp",
        tools=_TOOLS,
        available_functions={"delete_old_files": executed},
        response_model=_Cleanup,
    )

    executed.assert_not_called()
    assert result == ""
