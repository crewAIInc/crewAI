from typing import Any

import pytest
from crewai.utilities.pydantic_schema_utils import create_model_from_schema
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("value_schema", "valid", "invalid", "normalized"),
    [
        ({"type": "integer"}, "3", "bad", 3),
        ({"type": "array", "items": {"type": "integer"}}, ["3"], ["bad"], [3]),
        (
            {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
            {"count": "3"},
            {"count": "bad"},
            {"count": 3},
        ),
    ],
)
def test_mapping_values_follow_their_schema(
    value_schema: dict[str, Any], valid: Any, invalid: Any, normalized: Any
) -> None:
    model = create_model_from_schema(
        {
            "type": "object",
            "properties": {
                "values": {"type": "object", "additionalProperties": value_schema}
            },
            "required": ["values"],
        }
    )
    assert model(values={"key": valid}).model_dump() == {"values": {"key": normalized}}
    with pytest.raises(ValidationError):
        model(values={"key": invalid})


def test_nullable_mapping_keeps_value_validation() -> None:
    model = create_model_from_schema(
        {
            "type": "object",
            "properties": {
                "values": {
                    "type": ["object", "null"],
                    "additionalProperties": {"type": "integer"},
                }
            },
            "required": ["values"],
        }
    )
    assert model(values=None).values is None
    assert model(values={}).values == {}
    with pytest.raises(ValidationError):
        model(values={"key": "bad"})


@pytest.mark.parametrize("extra", [{}, {"additionalProperties": True}])
def test_untyped_mapping_stays_open(extra: dict[str, Any]) -> None:
    model = create_model_from_schema(
        {
            "type": "object",
            "properties": {"values": {"type": "object", **extra}},
            "required": ["values"],
        }
    )
    assert model(values={"key": [1, "two"]}).values == {"key": [1, "two"]}
