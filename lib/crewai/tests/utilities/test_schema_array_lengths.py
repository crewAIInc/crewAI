"""Tool-schema round trips must retain array length constraints."""

import pytest
from crewai.utilities.pydantic_schema_utils import create_model_from_schema
from pydantic import BaseModel, Field, ValidationError


class Batch(BaseModel):
    values: list[int] = Field(min_length=2, max_length=3)


class NullableBatch(BaseModel):
    values: list[int] | None = Field(min_length=2, max_length=3)


@pytest.mark.parametrize("original", [Batch, NullableBatch])
@pytest.mark.parametrize("length", [0, 1, 2, 3, 4])
def test_round_trip_retains_array_lengths(
    original: type[BaseModel], length: int
) -> None:
    restored = create_model_from_schema(original.model_json_schema())
    values = list(range(length))
    if 2 <= length <= 3:
        assert restored(values=values).values == values
    else:
        with pytest.raises(ValidationError):
            restored(values=values)


def test_nullable_array_still_accepts_none() -> None:
    restored = create_model_from_schema(NullableBatch.model_json_schema())
    assert restored(values=None).values is None


def test_zero_max_items_is_preserved() -> None:
    restored = create_model_from_schema(
        {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "integer"}, "maxItems": 0}
            },
            "required": ["values"],
        }
    )
    assert restored(values=[]).values == []
    with pytest.raises(ValidationError):
        restored(values=[1])
