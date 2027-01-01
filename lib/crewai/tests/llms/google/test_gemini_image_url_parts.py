"""OpenAI-style ``image_url`` content parts on the native Gemini provider.

``StepExecutor`` builds vision observations as ``{"type": "image_url",
"image_url": {"url": "data:image/png;base64,..."}}`` (the format the OpenAI
SDK and the other native providers read). Gemini's formatter only knew the
Gemini ``inlineData`` / ``fileData`` shapes, so such a part matched no branch
and the image was dropped without a word - the model answered without ever
seeing it. A base64 data URI is now decoded into an inline-data part, and a
part that cannot be used is logged and skipped instead of disappearing.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

import pytest
from google.genai import types

from crewai.llms.providers.gemini.completion import GeminiCompletion

PNG_BYTES = bytes(range(256))


def _llm() -> GeminiCompletion:
    return GeminiCompletion(model="gemini-2.0-flash-001", api_key="test-key")


def _data_uri(data: bytes, mime_type: str = "image/png") -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode()}"


def _image_part(url: Any) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def _parts(content: list[dict[str, Any]] | dict[str, Any]) -> list[types.Part]:
    message = content if isinstance(content, list) else [content]
    contents, _ = _llm()._format_messages_for_gemini(
        [{"role": "user", "content": message}]
    )
    return list(contents[0].parts or [])


def test_image_url_data_uri_becomes_an_inline_data_part() -> None:
    parts = _parts(
        [
            {"type": "text", "text": "Describe this."},
            _image_part(_data_uri(PNG_BYTES)),
        ]
    )

    assert len(parts) == 2
    assert parts[0].text == "Describe this."
    assert parts[1].inline_data is not None
    assert parts[1].inline_data.data == PNG_BYTES
    assert parts[1].inline_data.mime_type == "image/png"


@pytest.mark.parametrize(
    "mime_type", ["image/png", "image/jpeg", "image/webp", "image/gif"]
)
def test_image_url_keeps_the_declared_media_type(mime_type: str) -> None:
    parts = _parts([_image_part(_data_uri(PNG_BYTES, mime_type))])

    assert len(parts) == 1
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.mime_type == mime_type
    assert parts[0].inline_data.data == PNG_BYTES


def test_image_url_data_uri_parameters_are_allowed() -> None:
    url = f"data:image/png;charset=utf-8;base64,{base64.b64encode(PNG_BYTES).decode()}"

    parts = _parts([_image_part(url)])

    assert len(parts) == 1
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.data == PNG_BYTES


def test_image_url_data_uri_may_percent_escape_base64_characters() -> None:
    encoded = (
        base64.b64encode(PNG_BYTES).decode().replace("+", "%2B").replace("/", "%2F")
    )
    assert "%2B" in encoded or "%2F" in encoded

    parts = _parts([_image_part(f"data:image/png;base64,{encoded}")])

    assert len(parts) == 1
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.data == PNG_BYTES


def test_image_url_data_uri_may_carry_line_breaks() -> None:
    encoded = base64.b64encode(PNG_BYTES).decode()
    wrapped = "\n".join(encoded[i : i + 76] for i in range(0, len(encoded), 76))

    parts = _parts([_image_part(f"data:image/png;base64,{wrapped}")])

    assert len(parts) == 1
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.data == PNG_BYTES


def test_image_url_accepts_a_bare_string_url() -> None:
    parts = _parts([{"type": "image_url", "image_url": _data_uri(PNG_BYTES)}])

    assert len(parts) == 1
    assert parts[0].inline_data is not None
    assert parts[0].inline_data.data == PNG_BYTES


def test_image_url_part_in_an_assistant_turn_is_converted_too() -> None:
    contents, _ = _llm()._format_messages_for_gemini(
        [
            {"role": "assistant", "content": [_image_part(_data_uri(PNG_BYTES))]},
            {"role": "user", "content": "What is in it?"},
        ]
    )

    assert contents[0].role == "model"
    assert contents[0].parts[0].inline_data.data == PNG_BYTES
    assert contents[1].parts[0].text == "What is in it?"


def test_external_image_url_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        parts = _parts(
            [
                {"type": "text", "text": "Describe this."},
                _image_part("https://example.com/cat.png"),
            ]
        )

    assert [part.text for part in parts] == ["Describe this."]
    assert "image_url" in caplog.text


def test_malformed_base64_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        parts = _parts([_image_part("data:image/png;base64,not base64!!")])

    assert parts == []
    assert "image_url" in caplog.text


def test_non_base64_data_uri_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        parts = _parts([_image_part("data:image/png,raw bytes")])

    assert parts == []
    assert "image_url" in caplog.text


def test_non_image_media_type_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        parts = _parts([_image_part(_data_uri(PNG_BYTES, "application/pdf"))])

    assert parts == []
    assert "image_url" in caplog.text


def test_image_url_without_a_url_is_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        parts = _parts([{"type": "image_url", "image_url": {}}])

    assert parts == []
    assert "image_url" in caplog.text


def test_gemini_inline_data_parts_still_work_alongside_image_url() -> None:
    inline = {
        "inlineData": {"mimeType": "image/png", "data": base64.b64encode(b"x").decode()}
    }

    parts = _parts([inline, _image_part(_data_uri(b"y"))])

    assert len(parts) == 2
    assert parts[0].inline_data.data == b"x"
    assert parts[1].inline_data.data == b"y"
