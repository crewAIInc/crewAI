"""`PlusAPIMixin` prints whatever shape a 422 response body comes in."""

import httpx
import pytest

from crewai_cli.command import PlusAPIMixin


def _command() -> PlusAPIMixin:
    # `_validate_response` needs no client, login or telemetry for a 422 body.
    command = PlusAPIMixin.__new__(PlusAPIMixin)
    command.placeholder = None
    return command


def test_string_detail_is_printed_once(capsys: pytest.CaptureFixture[str]) -> None:
    """A FastAPI-style ``{"detail": "..."}`` body is one message, not characters."""
    response = httpx.Response(422, json={"detail": "Model X is invalid"})

    with pytest.raises(SystemExit):
        _command()._validate_response(response)

    output = capsys.readouterr().out
    assert output.count("Model X is invalid") == 1
    assert "* Detail Model X is invalid" in output


def test_non_list_value_is_printed_instead_of_raising(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 422 body need not map each field to a list of messages."""
    response = httpx.Response(422, json={"count": 3})

    with pytest.raises(SystemExit):
        _command()._validate_response(response)

    assert "* Count 3" in capsys.readouterr().out
