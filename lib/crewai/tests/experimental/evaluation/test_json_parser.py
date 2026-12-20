"""Tests for extract_json_from_llm_response."""

import pytest

from crewai.experimental.evaluation.json_parser import extract_json_from_llm_response


def test_returns_json_object() -> None:
    assert extract_json_from_llm_response('{"score": 8}') == {"score": 8}


def test_returns_object_from_code_block() -> None:
    assert extract_json_from_llm_response('```json\n{"score": 8}\n```') == {
        "score": 8
    }


@pytest.mark.parametrize(
    "text",
    ["[1, 2]", "42", '"hi"', "true", "null", "```json\n[1]\n```"],
)
def test_non_object_json_raises_value_error(text: str) -> None:
    with pytest.raises(ValueError, match="No valid JSON found"):
        extract_json_from_llm_response(text)


def test_skips_non_object_block_for_later_object() -> None:
    text = '```json\n[1]\n```\n```json\n{"score": 8}\n```'
    assert extract_json_from_llm_response(text) == {"score": 8}
