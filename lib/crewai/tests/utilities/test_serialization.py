from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum, IntEnum
from typing import Any, List
import uuid

import pytest
from crewai.utilities.serialization import to_serializable, to_string
from pydantic import BaseModel, Field


class Address(BaseModel):
    street: str
    city: str
    country: str


class Person(BaseModel):
    name: str
    age: int
    address: Address
    birthday: date
    skills: List[str]


class Container(BaseModel):
    payload: BaseModel | None = None


class Hook(BaseModel):
    name: str
    callback: Callable[[], None]
    secret: str = Field(exclude=True)


@dataclass
class DataclassPerson:
    name: str
    address: Address
    skills: tuple[str, ...]


@pytest.mark.parametrize(
    "test_input,expected",
    [
        ({"text": "hello world"}, {"text": "hello world"}),
        ({"number": 42}, {"number": 42}),
        ({"decimal": 3.14}, {"decimal": 3.14}),
        ({"flag": True}, {"flag": True}),
        ({"empty": None}, {"empty": None}),
        ({"list": [1, 2, 3]}, {"list": [1, 2, 3]}),
        ({"tuple": (1, 2, 3)}, {"tuple": [1, 2, 3]}),
        ({"set": {1, 2, 3}}, {"set": [1, 2, 3]}),
        ({"nested": [1, [2, 3], {4, 5}]}, {"nested": [1, [2, 3], [4, 5]]}),
    ],
)
def test_basic_serialization(test_input, expected):
    result = to_serializable(test_input)
    assert result == expected


@pytest.mark.parametrize(
    "input_date,expected",
    [
        (date(2024, 1, 1), "2024-01-01"),
        (datetime(2024, 1, 1, 12, 30), "2024-01-01T12:30:00"),
    ],
)
def test_temporal_serialization(input_date, expected):
    result = to_serializable({"date": input_date})
    assert result["date"] == expected


@pytest.mark.parametrize(
    "key,value,expected_key_type",
    [
        (("tuple", "key"), "value", str),
        (None, "value", str),
        (123, "value", str),
        ("normal", "value", str),
    ],
)
def test_dictionary_key_serialization(key, value, expected_key_type):
    result = to_serializable({key: value})
    assert len(result) == 1
    result_key = next(iter(result.keys()))
    assert isinstance(result_key, expected_key_type)
    assert result[result_key] == value


@pytest.mark.parametrize(
    "callable_obj,expected_in_result",
    [
        (lambda x: x * 2, "lambda"),
        (str.upper, "upper"),
    ],
)
def test_callable_serialization(callable_obj, expected_in_result):
    result = to_serializable({"func": callable_obj})
    assert isinstance(result["func"], str)
    assert expected_in_result in result["func"].lower()


def test_pydantic_model_serialization():
    address = Address(street="123 Main St", city="Tech City", country="Pythonia")

    person = Person(
        name="John Doe",
        age=30,
        address=address,
        birthday=date(1994, 1, 1),
        skills=["Python", "Testing"],
    )

    data = {
        "single_model": address,
        "nested_model": person,
        "model_list": [address, address],
        "model_dict": {"home": address},
    }

    result = to_serializable(data)
    assert (
        to_string(result)
        == '{"single_model": {"street": "123 Main St", "city": "Tech City", "country": "Pythonia"}, "nested_model": {"name": "John Doe", "age": 30, "address": {"street": "123 Main St", "city": "Tech City", "country": "Pythonia"}, "birthday": "1994-01-01", "skills": ["Python", "Testing"]}, "model_list": [{"street": "123 Main St", "city": "Tech City", "country": "Pythonia"}, {"street": "123 Main St", "city": "Tech City", "country": "Pythonia"}], "model_dict": {"home": {"street": "123 Main St", "city": "Tech City", "country": "Pythonia"}}}'
    )


def test_polymorphic_field_serializes_concrete_subclass():
    container = Container(
        payload=Address(street="1 Main", city="Tech City", country="Pythonia")
    )

    assert to_serializable(container) == {
        "payload": {"street": "1 Main", "city": "Tech City", "country": "Pythonia"}
    }


def test_dataclass_serialization_recurses_into_nested_values():
    person = DataclassPerson(
        name="Ada",
        address=Address(street="1 Loop", city="Compute", country="Pythonia"),
        skills=("Python", "Math"),
    )

    assert to_serializable(person) == {
        "name": "Ada",
        "address": {
            "street": "1 Loop",
            "city": "Compute",
            "country": "Pythonia",
        },
        "skills": ["Python", "Math"],
    }


def test_depth_limit():
    """Test max depth handling with a deeply nested structure"""

    def create_nested(depth):
        if depth == 0:
            return "value"
        return {"next": create_nested(depth - 1)}

    deep_structure = create_nested(10)
    result = to_serializable(deep_structure)

    assert result == {
        "next": {
            "next": {
                "next": {
                    "next": {
                        "next": "{'next': {'next': {'next': {'next': {'next': 'value'}}}}}"
                    }
                }
            }
        }
    }


def test_depth_limit_keeps_scalars_at_the_limit():
    # A tool call's nested arguments reach stream frames five levels down.
    nested = {"a": {"b": {"c": {"d": ["x", 1, None, uuid.UUID(int=1), date(2024, 1, 2)]}}}}
    assert to_serializable(nested) == {
        "a": {"b": {"c": {"d": ["x", 1, None, str(uuid.UUID(int=1)), "2024-01-02"]}}}
    }


@pytest.mark.parametrize("max_depth", [0, -1])
def test_non_positive_max_depth_disables_depth_limit(max_depth):
    def create_nested(depth):
        if depth == 0:
            return "value"
        return {"next": create_nested(depth - 1)}

    assert to_serializable(create_nested(10), max_depth=max_depth) == create_nested(10)


def test_unlimited_depth_still_detects_dataclass_cycles():
    @dataclass
    class Node:
        child: Any = None

    node = Node()
    node.child = node

    assert to_serializable(node, max_depth=0) == {"child": "<circular_ref:Node>"}


def test_exclude_keys():
    result = to_serializable({"key1": "value1", "key2": "value2"}, exclude={"key1"})
    assert result == {"key2": "value2"}

    model = Person(
        name="John Doe",
        age=30,
        address=Address(street="123 Main St", city="Tech City", country="Pythonia"),
        birthday=date(1994, 1, 1),
        skills=["Python", "Testing"],
    )
    result = to_serializable(model, exclude={"address"})
    assert result == {
        "name": "John Doe",
        "age": 30,
        "birthday": "1994-01-01",
        "skills": ["Python", "Testing"],
    }


def test_a_model_that_cannot_be_dumped_still_leaves_out_its_excluded_fields():
    def callback() -> None:
        pass

    result = to_serializable(Hook(name="h", callback=callback, secret="s3cret"))

    assert result["name"] == "h"
    assert "callback" in result["callback"]
    assert "secret" not in result
    assert "s3cret" not in str(result)


class Status(Enum):
    OK = "ok"


class Count(IntEnum):
    ONE = 1


class Day(Enum):
    NEW_YEAR = date(2024, 1, 1)


class Pair(Enum):
    VAL = (1, 2)


class Ratio(Enum):
    HALF = 0.5


class Ident(Enum):
    UID = uuid.UUID("123e4567-e89b-12d3-a456-426614174000")


def test_enum_serializes_to_declared_value():
    assert to_serializable({"status": Status.OK}) == {"status": "ok"}
    assert to_serializable({"n": Count.ONE}) == {"n": 1}
    assert to_serializable({"d": Day.NEW_YEAR}) == {"d": "2024-01-01"}
    assert to_serializable({"t": Pair.VAL}) == {"t": [1, 2]}
    assert to_serializable({"r": Ratio.HALF}) == {"r": 0.5}
    assert to_serializable({"u": Ident.UID}) == {
        "u": "123e4567-e89b-12d3-a456-426614174000"
    }
    assert to_serializable({"list": [Status.OK, Count.ONE]}) == {"list": ["ok", 1]}


def test_enum_keys_are_deterministic():
    assert to_serializable({Status.OK: 1}) == {"ok": 1}
    assert to_serializable({Day.NEW_YEAR: 1}) == {"2024-01-01": 1}
    assert to_serializable({Pair.VAL: 1}) == {"[1, 2]": 1}
    assert to_serializable({Ratio.HALF: 1}) == {"0.5": 1}
    assert to_serializable({Ident.UID: 1}) == {
        "123e4567-e89b-12d3-a456-426614174000": 1
    }
    first = list(to_serializable({Status.OK: 1}).keys())[0]
    assert first == "ok"


def test_equivalent_enum_values_share_a_key():
    """Two enums holding the same value must not produce different keys."""

    class OtherRatio(Enum):
        HALF = 0.5

    class OtherIdent(Enum):
        UID = uuid.UUID("123e4567-e89b-12d3-a456-426614174000")

    ratio_key = list(to_serializable({Ratio.HALF: 1}).keys())[0]
    other_ratio_key = list(to_serializable({OtherRatio.HALF: 1}).keys())[0]
    assert ratio_key == other_ratio_key == "0.5"

    ident_key = list(to_serializable({Ident.UID: 1}).keys())[0]
    other_ident_key = list(to_serializable({OtherIdent.UID: 1}).keys())[0]
    assert ident_key == other_ident_key == "123e4567-e89b-12d3-a456-426614174000"


def test_enum_unwrap_keeps_depth_budget():
    assert to_serializable(Status.OK, max_depth=1) == "ok"


def test_enum_result_is_json_compatible():
    import json

    value = to_serializable({"a": Status.OK, "n": Count.ONE, Status.OK: 1})
    assert json.loads(json.dumps(value)) == {"a": "ok", "n": 1, "ok": 1}


def test_tuple_key_elements_normalize_like_top_level_keys():
    # Elements inside a tuple key must collapse to their native forms, so
    # equivalent tuples share one key — the property pinned at top level.
    assert to_serializable({(Status.OK,): 1}) == {"[\"ok\"]": 1}
    assert to_serializable({("ok",): 1}) == {"[\"ok\"]": 1}
    assert to_serializable({(Count.ONE,): 1}) == {"[1]": 1}
    assert to_serializable({(1,): 1}) == {"[1]": 1}
    uid_key = "[\"123e4567-e89b-12d3-a456-426614174000\"]"
    assert to_serializable({(Ident.UID,): 1}) == {uid_key: 1}
    assert to_serializable({(uuid.UUID("123e4567-e89b-12d3-a456-426614174000"),): 1}) == {uid_key: 1}
    assert to_serializable({(Day.NEW_YEAR,): 1}) == {"[\"2024-01-01\"]": 1}
    assert to_serializable({(date(2024, 1, 1),): 1}) == {"[\"2024-01-01\"]": 1}
    # Nested tuples recurse deterministically; string elements render with
    # JSON quoting.
    assert to_serializable({((1, 2), (3,)): 1}) == {"[[1, 2], [3]]": 1}
    assert to_serializable({("a", "b"): 1}) == {"[\"a\", \"b\"]": 1}


def test_bool_and_float_keys_keep_distinct_literal_forms():
    """True, 1 and 1.0 compare and hash equal in Python, but one dict can
    only ever hold a single one of them; the serializer keeps their distinct
    literal key forms (JSON likewise keeps true, 1 and 1.0 distinct). Pinned
    as intended behavior."""

    assert to_serializable({True: 1}) == {"True": 1}
    assert to_serializable({1: 1}) == {"1": 1}
    assert to_serializable({1.0: 1}) == {"1.0": 1}
