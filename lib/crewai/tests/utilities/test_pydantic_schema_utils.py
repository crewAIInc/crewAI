"""Tests for pydantic_schema_utils module.

Covers:
- create_model_from_schema: type mapping, required/optional, enums, formats,
  nested objects, arrays, unions, allOf, $ref, model_name, enrich_descriptions
- Schema transformation helpers: resolve_refs, force_additional_properties_false,
  strip_unsupported_formats, ensure_type_in_schemas, convert_oneof_to_anyof,
  ensure_all_properties_required, strip_null_from_types, build_rich_field_description,
  allows_additional_properties
- End-to-end MCP tool schema conversion
"""

from __future__ import annotations

import datetime
from copy import deepcopy
from pathlib import Path
import re
import socket
import subprocess
import sys
import textwrap
from typing import Any
import urllib.request

import pytest
from pydantic import BaseModel, ValidationError

from crewai.utilities.pydantic_schema_utils import (
    allows_additional_properties,
    build_rich_field_description,
    convert_oneof_to_anyof,
    create_model_from_schema,
    ensure_all_properties_required,
    ensure_type_in_schemas,
    force_additional_properties_false,
    generate_model_description,
    resolve_refs,
    sanitize_tool_params_for_openai_strict,
    strip_null_from_types,
    strip_unsupported_formats,
)


class TestSimpleTypes:
    def test_string_field(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(name="Alice")
        assert obj.name == "Alice"

    def test_integer_field(self) -> None:
        schema = {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(count=42)
        assert obj.count == 42

    def test_number_field(self) -> None:
        schema = {
            "type": "object",
            "properties": {"score": {"type": "number"}},
            "required": ["score"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(score=3.14)
        assert obj.score == pytest.approx(3.14)

    def test_boolean_field(self) -> None:
        schema = {
            "type": "object",
            "properties": {"active": {"type": "boolean"}},
            "required": ["active"],
        }
        Model = create_model_from_schema(schema)
        assert Model(active=True).active is True

    def test_null_field(self) -> None:
        schema = {
            "type": "object",
            "properties": {"value": {"type": "null"}},
            "required": ["value"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(value=None)
        assert obj.value is None


class TestRequiredOptional:
    def test_required_field_has_no_default(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        Model = create_model_from_schema(schema)
        with pytest.raises(Exception):
            Model()

    def test_optional_field_defaults_to_none(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": [],
        }
        Model = create_model_from_schema(schema)
        obj = Model()
        assert obj.name is None

    def test_field_with_explicit_non_null_default_stays_non_nullable(self) -> None:
        """A field omitted from ``required`` but carrying an explicit default
        is already usable when omitted, so it must not be made nullable.

        This is the ``model_json_schema() -> create_model_from_schema()``
        round-trip used to persist tool schemas: ``limit: int = 10`` produces
        ``{"type": "integer", "default": 10}`` and must not come back as
        ``Optional[int]`` that silently accepts ``None``.
        """
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
                "include_snippets": {"type": "boolean", "default": True},
                "note": {"type": "string", "default": ""},
            },
            "required": ["query"],
        }
        Model = create_model_from_schema(schema)

        assert Model.model_fields["limit"].annotation is int
        assert Model.model_fields["include_snippets"].annotation is bool
        assert Model.model_fields["note"].annotation is str

        obj = Model(query="x")
        assert obj.limit == 10
        assert obj.include_snippets is True
        assert obj.note == ""

        for field in ("limit", "include_snippets", "note"):
            with pytest.raises(Exception):
                Model(query="x", **{field: None})

    def test_field_with_explicit_null_default_remains_nullable(self) -> None:
        """An explicit ``default: null`` must keep accepting ``None``."""
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": None},
            },
            "required": ["query"],
        }
        Model = create_model_from_schema(schema)
        assert Model(query="x").limit is None
        assert Model(query="x", limit=None).limit is None

    def test_mixed_required_optional(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "label": {"type": "string"},
            },
            "required": ["id"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(id=1)
        assert obj.id == 1
        assert obj.label is None


class TestEnumLiteral:
    def test_string_enum(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
            },
            "required": ["color"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(color="red")
        assert obj.color == "red"

    def test_string_enum_rejects_invalid(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
            },
            "required": ["color"],
        }
        Model = create_model_from_schema(schema)
        with pytest.raises(Exception):
            Model(color="yellow")

    def test_const_value(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "kind": {"const": "fixed"},
            },
            "required": ["kind"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(kind="fixed")
        assert obj.kind == "fixed"


class TestFormatMapping:
    def test_date_format(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "birthday": {"type": "string", "format": "date"},
            },
            "required": ["birthday"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(birthday=datetime.date(2000, 1, 15))
        assert obj.birthday == datetime.date(2000, 1, 15)

    def test_datetime_format(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "created_at": {"type": "string", "format": "date-time"},
            },
            "required": ["created_at"],
        }
        Model = create_model_from_schema(schema)
        dt = datetime.datetime(2025, 6, 1, 12, 0, 0)
        obj = Model(created_at=dt)
        assert obj.created_at == dt

    def test_time_format(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "alarm": {"type": "string", "format": "time"},
            },
            "required": ["alarm"],
        }
        Model = create_model_from_schema(schema)
        t = datetime.time(8, 30)
        obj = Model(alarm=t)
        assert obj.alarm == t


class TestNestedObjects:
    def test_nested_object_creates_model(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {
                        "street": {"type": "string"},
                        "city": {"type": "string"},
                    },
                    "required": ["street", "city"],
                },
            },
            "required": ["address"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(address={"street": "123 Main", "city": "Springfield"})
        assert obj.address.street == "123 Main"
        assert obj.address.city == "Springfield"

    def test_object_without_properties_returns_dict(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "metadata": {"type": "object"},
            },
            "required": ["metadata"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(metadata={"key": "value"})
        assert obj.metadata == {"key": "value"}


class TestTypedArrays:
    def test_array_of_strings(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["tags"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(tags=["a", "b", "c"])
        assert obj.tags == ["a", "b", "c"]

    def test_array_of_objects(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                    },
                },
            },
            "required": ["items"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(items=[{"id": 1}, {"id": 2}])
        assert len(obj.items) == 2
        assert obj.items[0].id == 1

    def test_untyped_array(self) -> None:
        schema = {
            "type": "object",
            "properties": {"data": {"type": "array"}},
            "required": ["data"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(data=[1, "two", 3.0])
        assert obj.data == [1, "two", 3.0]


class TestUnionTypes:
    def test_anyof_string_or_integer(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "value": {
                    "anyOf": [{"type": "string"}, {"type": "integer"}],
                },
            },
            "required": ["value"],
        }
        Model = create_model_from_schema(schema)
        assert Model(value="hello").value == "hello"
        assert Model(value=42).value == 42

    def test_oneof(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "value": {
                    "oneOf": [{"type": "string"}, {"type": "number"}],
                },
            },
            "required": ["value"],
        }
        Model = create_model_from_schema(schema)
        assert Model(value="hello").value == "hello"
        assert Model(value=3.14).value == pytest.approx(3.14)

    def test_type_array_nullable_string_with_format(self) -> None:
        """type: ["string", "null"] -- the .NET/System.Text.Json-style way
        of expressing an optional field, as opposed to Pydantic's own
        anyOf-based form. Seen in real MCP tool schemas from non-Python
        servers (e.g. Equibles' ListCompanyDocuments startDate/endDate
        filters). The format="date-time" here (also straight from that
        real schema) is applied by the existing FORMAT_TYPE_MAP logic once
        the list-form type no longer raises, so the field lands as a real
        datetime rather than str -- that's the pre-existing, correct
        behavior for any date-time-formatted field, not something this fix
        changes."""
        schema = {
            "type": "object",
            "properties": {
                "startDate": {
                    "description": "Optional start date filter in YYYY-MM-DD format",
                    "type": ["string", "null"],
                    "format": "date-time",
                    "default": None,
                },
            },
        }
        Model = create_model_from_schema(schema)
        assert Model(startDate="2026-01-01").startDate == datetime.datetime(
            2026, 1, 1
        )
        assert Model(startDate=None).startDate is None
        assert Model().startDate is None

    def test_type_array_nullable_string_no_format(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "note": {"type": ["string", "null"]},
            },
        }
        Model = create_model_from_schema(schema)
        assert Model(note="hello").note == "hello"
        assert Model(note=None).note is None
        assert Model().note is None

    def test_type_array_multiple_non_null(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "value": {"type": ["string", "integer", "null"]},
            },
        }
        Model = create_model_from_schema(schema)
        assert Model(value="hello").value == "hello"
        assert Model(value=42).value == 42
        assert Model(value=None).value is None

    def test_type_array_single_element(self) -> None:
        schema = {
            "type": "object",
            "properties": {"value": {"type": ["string"]}},
            "required": ["value"],
        }
        Model = create_model_from_schema(schema)
        assert Model(value="hello").value == "hello"

    def test_type_array_required_nullable_string_with_format(self) -> None:
        """A required-but-nullable formatted field, e.g. `{"type":
        ["string", "null"], "format": "date-time"}` inside a "required"
        list -- a valid JSON Schema shape meaning the key must be present
        but its value may be null. Before this fix, the FORMAT_TYPE_MAP
        override in `_json_schema_to_pydantic_field` replaced the whole
        `Union[datetime, None]` with plain `datetime`, so passing `None`
        would fail validation even though the schema explicitly allows it.
        The `not is_required` Optional-rewrap at the end of that function
        doesn't fire for required fields, so this case wasn't masked the
        way the non-required version (test above) was.
        """
        schema = {
            "type": "object",
            "properties": {
                "startDate": {
                    "type": ["string", "null"],
                    "format": "date-time",
                },
            },
            "required": ["startDate"],
        }
        Model = create_model_from_schema(schema)
        assert Model(startDate="2026-01-01").startDate == datetime.datetime(
            2026, 1, 1
        )
        assert Model(startDate=None).startDate is None
        with pytest.raises(Exception):
            Model()

    def test_type_array_multiple_non_null_with_format(self) -> None:
        """A list-form type with more than one non-null member plus a
        recognized format, e.g. `{"type": ["string", "integer", "null"],
        "format": "date-time"}`. Before this fix, the FORMAT_TYPE_MAP
        override collapsed the entire Union down to plain `datetime`,
        silently dropping the `integer` alternative regardless of whether
        the field was required. The fix narrows only the `str` member of
        the union to the formatted type, leaving `integer` and `None`
        alone.
        """
        schema = {
            "type": "object",
            "properties": {
                "value": {
                    "type": ["string", "integer", "null"],
                    "format": "date-time",
                },
            },
        }
        Model = create_model_from_schema(schema)
        assert Model(value="2026-01-01").value == datetime.datetime(2026, 1, 1)
        assert Model(value=42).value == 42
        assert Model(value=None).value is None


    @pytest.mark.parametrize("type_", [["object", "null"], ["null", "object"]])
    def test_type_array_required_nullable_object(self, type_: list[str]) -> None:
        schema = {
            "type": "object",
            "properties": {
                "home": {
                    "type": type_,
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
            "required": ["home"],
        }
        Model = create_model_from_schema(schema)
        assert Model(home={"city": "Lisbon"}).home.city == "Lisbon"
        assert Model(home=None).home is None
        with pytest.raises(ValueError, match="home\n  Field required"):
            Model()
        with pytest.raises(ValueError, match=r"home\.city\n  Field required"):
            Model(home={})

    def test_type_array_nullable_object_items(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "stops": {
                    "type": "array",
                    "items": {
                        "type": ["object", "null"],
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
            "required": ["stops"],
        }
        Model = create_model_from_schema(schema)
        stops = Model(stops=[{"city": "Lisbon"}, None]).stops
        assert (stops[0].city, stops[1]) == ("Lisbon", None)

    def test_type_array_definition_shared_by_two_objects(self) -> None:
        """Each reference to a nullable definition validates against that
        definition, not against the object that referred to it first."""
        schema = {
            "title": "SearchArgs",
            "type": "object",
            "properties": {
                "filter": {
                    "type": ["object", "null"],
                    "properties": {"created": {"$ref": "#/$defs/Range"}},
                    "required": [],
                },
                "query": {"type": "string"},
                "page": {"$ref": "#/$defs/Range"},
            },
            "required": ["query", "page"],
            "$defs": {
                "Range": {
                    "type": ["null", "object"],
                    "properties": {"start": {"type": "integer"}},
                    "required": [],
                },
            },
        }
        Model = create_model_from_schema(schema)
        args = Model.model_validate(
            {"filter": {"created": {"start": 1}}, "query": "q", "page": {"start": 2}}
        )
        assert (args.filter.created.start, args.page.start) == (1, 2)
        assert Model(query="q", page=None).page is None
        with pytest.raises(
            ValueError, match=r"page\.created\n  Extra inputs are not permitted"
        ):
            Model(query="q", page={"created": {"start": 1}})

    def test_type_array_string_beside_an_allof_object(self) -> None:
        """A nullable string stays a string when the schema also holds an
        ``allOf`` object; it is not validated against that object's model."""
        owner = {"name": "Ana", "email": "ana@example.com"}
        schema = {
            "type": "object",
            "properties": {
                "owner": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                            "required": ["name"],
                        },
                        {
                            "type": "object",
                            "properties": {"email": {"type": "string"}},
                            "required": ["email"],
                        },
                    ],
                },
                "title": {"type": "string"},
                "note": {"type": ["string", "null"]},
                "comment": {
                    "type": "object",
                    "properties": {"text": {"type": ["string", "null"]}},
                    "required": ["text"],
                },
            },
            "required": ["owner", "title", "note", "comment"],
        }
        Model = create_model_from_schema(schema)
        args = Model(owner=owner, title="Trip", note="hi", comment={"text": "hello"})
        assert (args.note, args.comment.text) == ("hi", "hello")
        args = Model(owner=owner, title="Trip", note=None, comment={"text": None})
        assert (args.note, args.comment.text) == (None, None)
        with pytest.raises(ValueError, match="note\n  Input should be a valid string"):
            Model(owner=owner, title="Trip", note=owner, comment={"text": "hello"})
        with pytest.raises(
            ValueError, match=r"comment\.text\n  Input should be a valid string"
        ):
            Model(owner=owner, title="Trip", note="hi", comment={"text": owner})

class TestAllOfMerging:
    def test_allof_merges_properties(self) -> None:
        schema = {
            "type": "object",
            "allOf": [
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
                {
                    "type": "object",
                    "properties": {"age": {"type": "integer"}},
                    "required": ["age"],
                },
            ],
        }
        Model = create_model_from_schema(schema)
        obj = Model(name="Alice", age=30)
        assert obj.name == "Alice"
        assert obj.age == 30

    def test_single_allof(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "item": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}},
                            "required": ["id"],
                        }
                    ]
                }
            },
            "required": ["item"],
        }
        Model = create_model_from_schema(schema)
        obj = Model(item={"id": 1})
        assert obj.item.id == 1


# $ref resolution


class TestRefResolution:
    def test_ref_in_property(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "item": {"$ref": "#/$defs/Item"},
            },
            "required": ["item"],
            "$defs": {
                "Item": {
                    "type": "object",
                    "title": "Item",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        }
        Model = create_model_from_schema(schema)
        obj = Model(item={"name": "Widget"})
        assert obj.item.name == "Widget"

    @pytest.mark.parametrize(
        "ref",
        [
            "http://169.254.169.254/latest/dynamic/instance-identity/document",
            "https://schemas.example.com/item.json#/Item",
            "item.json",
        ],
    )
    def test_a_ref_outside_the_schema_is_refused_without_fetching_it(
        self, ref: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fetched: list[Any] = []

        def fetch(target: Any, *_: Any, **__: Any) -> Any:
            fetched.append(target)
            raise AssertionError("schema loading must not fetch")

        monkeypatch.setattr(urllib.request, "urlopen", fetch)
        monkeypatch.setattr(socket, "create_connection", fetch)
        schema = {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"$ref": ref}}},
        }

        with pytest.raises(
            ValueError,
            match=f"JSON Schema \\$ref {re.escape(repr(ref))} points outside the "
            "schema; only local refs starting with '#' are allowed",
        ):
            create_model_from_schema(schema)
        assert fetched == []

    def test_a_file_ref_is_refused_without_reading_the_file(
        self, tmp_path: Path
    ) -> None:
        leaked = tmp_path / "secret.json"
        leaked.write_text('{"type": "string", "description": "file contents"}')
        schema = {
            "type": "object",
            "properties": {"x": {"$ref": leaked.as_uri()}},
        }

        with pytest.raises(ValueError, match="points outside the schema"):
            create_model_from_schema(schema)

    def test_a_remote_ref_in_a_circular_schema_is_refused(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "node": {"$ref": "#/$defs/Node"},
                "extra": {"$ref": "http://internal.example/admin.json"},
            },
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"child": {"$ref": "#/$defs/Node"}},
                },
            },
        }

        with pytest.raises(ValueError, match="points outside the schema"):
            create_model_from_schema(schema)

    def test_refs_to_one_definition_share_a_model(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "home": {"$ref": "#/$defs/Address"},
                "work": {"$ref": "#/$defs/Address"},
            },
            "required": ["home", "work"],
            "$defs": {"Address": _ADDRESS},
        }
        Model = create_model_from_schema(schema)

        fields = Model.model_fields
        assert fields["home"].annotation is fields["work"].annotation
        assert len(Model.model_json_schema()["$defs"]) == 1

    def test_ref_to_a_ref_reaches_the_definition(self) -> None:
        schema = {
            "type": "object",
            "properties": {"home": {"$ref": "#/$defs/Alias"}},
            "required": ["home"],
            "$defs": {"Alias": {"$ref": "#/$defs/Address"}, "Address": _ADDRESS},
        }
        Model = create_model_from_schema(schema)

        assert Model(home={"street": "Main"}).home.street == "Main"

    def test_ref_pointer_can_pass_through_another_ref(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "home": {"$ref": "#/$defs/Address"},
                "street": {"$ref": "#/properties/home/properties/street"},
            },
            "$defs": {"Address": _ADDRESS},
        }
        Model = create_model_from_schema(schema)

        assert Model.model_fields["street"].description == "Street line"
        assert Model(street="Main").street == "Main"

    @pytest.mark.parametrize(
        ("name", "ref"),
        [
            ("a/b", "#/$defs/a~1b"),
            ("a~b", "#/$defs/a~0b"),
            ("a b", "#/$defs/a%20b"),
            ("ünï", "#/$defs/ünï"),
        ],
    )
    def test_ref_pointer_escapes(self, name: str, ref: str) -> None:
        schema = {
            "type": "object",
            "properties": {"x": {"$ref": ref}},
            "required": ["x"],
            "$defs": {name: {"type": "integer"}},
        }
        Model = create_model_from_schema(schema)

        assert Model.model_fields["x"].annotation is int

    def test_ref_pointer_indexes_a_list(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "first": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                "second": {"$ref": "#/properties/first/anyOf/1"},
            },
            "required": ["second"],
        }
        Model = create_model_from_schema(schema)

        assert Model.model_fields["second"].annotation is str

    def test_top_level_ref_with_nested_refs(self) -> None:
        schema = {
            "$ref": "#/$defs/Person",
            "$defs": {
                "Person": {
                    "type": "object",
                    "title": "Person",
                    "properties": {"home": {"$ref": "#/$defs/Address"}},
                    "required": ["home"],
                },
                "Address": _ADDRESS,
            },
        }
        Model = create_model_from_schema(schema)

        assert Model.__name__ == "Person"
        assert Model(home={"street": "Main"}).home.street == "Main"

    def test_broken_ref_in_an_unused_definition_is_ignored(self) -> None:
        schema = {
            "type": "object",
            "properties": {"home": {"$ref": "#/$defs/Address"}},
            "required": ["home"],
            "$defs": {"Address": _ADDRESS, "Unused": {"$ref": "#/$defs/Missing"}},
        }
        Model = create_model_from_schema(schema)

        assert Model(home={"street": "Main"}).home.street == "Main"

    def test_ref_to_a_missing_definition_raises(self) -> None:
        schema = {
            "type": "object",
            "properties": {"home": {"$ref": "#/$defs/Nope"}},
            "$defs": {},
        }

        with pytest.raises(KeyError, match="Nope"):
            create_model_from_schema(schema)

    def test_keys_beside_a_ref_are_not_merged_into_its_target(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "home": {"$ref": "#/$defs/Address", "description": "Where they live"},
            },
            "$defs": {"Address": _ADDRESS},
        }
        Model = create_model_from_schema(schema)

        assert Model.model_fields["home"].description == "A postal address"

    def test_property_named_ref_resolves_like_any_other(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "$ref": {"$ref": "#/$defs/Address"},
                "home": {"$ref": "#/$defs/Address"},
            },
            "$defs": {"Address": _ADDRESS},
        }
        Model = create_model_from_schema(schema)

        assert {name: f.description for name, f in Model.model_fields.items()} == {
            "$ref": "A postal address",
            "home": "A postal address",
        }

    def test_schema_is_not_modified(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "home": {"$ref": "#/$defs/Address"},
                "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}},
            },
            "$defs": {"Address": _ADDRESS, "Tag": {"type": "string"}},
        }
        before = deepcopy(schema)

        create_model_from_schema(schema)

        assert schema == before

    def test_refs_resolve_without_jsonref(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent(
                    """
                    import sys; sys.modules['jsonref'] = None
                    from crewai.utilities.pydantic_schema_utils import (
                        create_model_from_schema,
                    )

                    Model = create_model_from_schema({
                        "type": "object",
                        "properties": {"node": {"$ref": "#/$defs/Node"}},
                        "$defs": {
                            "Node": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "child": {"$ref": "#/$defs/Node"},
                                },
                            },
                        },
                    })
                    print(Model(node={"name": "a", "child": {"name": "b"}}).node.child.name)
                    """
                ),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[-1] == "b"


_ADDRESS = {
    "type": "object",
    "title": "Address",
    "description": "A postal address",
    "properties": {"street": {"type": "string", "description": "Street line"}},
    "required": ["street"],
}


# model_name parameter


class TestModelName:
    def test_model_name_override(self) -> None:
        schema = {
            "type": "object",
            "title": "OriginalName",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        }
        Model = create_model_from_schema(schema, model_name="CustomSchema")
        assert Model.__name__ == "CustomSchema"

    def test_model_name_fallback_to_title(self) -> None:
        schema = {
            "type": "object",
            "title": "FromTitle",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        }
        Model = create_model_from_schema(schema)
        assert Model.__name__ == "FromTitle"

    def test_model_name_fallback_to_dynamic(self) -> None:
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        }
        Model = create_model_from_schema(schema)
        assert Model.__name__ == "DynamicModel"


# Property names that collide with BaseModel attributes
#
# Pydantic warns that such a field "shadows an attribute in parent BaseModel". The
# warning is cosmetic and is left on: the field keeps its own name everywhere, which
# is what tools, flow state restore and structured output read.


class TestRecursiveModelNames:
    """Pydantic evaluates the name a recursive model refers to itself by."""

    @staticmethod
    def _tree(title: str | None, ref: str = "#/$defs/Node") -> dict[str, Any]:
        node: dict[str, Any] = {
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "child": {"anyOf": [{"$ref": ref}, {"type": "null"}]},
            },
        }
        return node if title is None else {"title": title, **node}

    @pytest.mark.parametrize("where", ["title", "nested_title", "property", "model_name"])
    def test_a_name_is_never_run_as_code(self, where: str, tmp_path: Path) -> None:
        marker = tmp_path / "ran"
        code = f"__import__('pathlib').Path({str(marker)!r}).touch() or int"
        # Property names are title-cased, which breaks ASCII code. Python reads these
        # letters as ASCII, and octal escapes have no case, so this one survives.
        octal = "".join(f"\\{ord(c):03o}" for c in str(marker))
        styled = "".join(chr(0x1D41A + ord(c) - 97) for c in "open")
        in_property = f"{styled}('{octal}','\\167') and {styled}"
        model_name = None
        if where == "title":
            schema = self._tree(code, ref="#")
            # A pointer to nowhere keeps "#" from being resolved up front.
            schema["$defs"] = {"Unused": {"$ref": "#/$defs/Missing"}}
        elif where == "model_name":
            schema, model_name = self._tree(None, ref="#"), code
            schema["$defs"] = {"Unused": {"$ref": "#/$defs/Missing"}}
        else:
            nested = where == "nested_title"
            schema = {
                "type": "object",
                "properties": {"" if nested else in_property: {"$ref": "#/$defs/Node"}},
                "$defs": {"Node": self._tree(code if nested else None)},
            }

        model = create_model_from_schema(schema, model_name=model_name)

        assert not marker.exists()
        assert model.__pydantic_complete__

    @pytest.mark.parametrize("title", ["My Node", "my-node", "Node[int]", "1st", "class"])
    def test_a_title_that_is_not_an_identifier_can_recurse(self, title: str) -> None:
        schema = {
            "type": "object",
            "properties": {"": {"$ref": "#/$defs/Node"}},
            "$defs": {"Node": self._tree(title)},
        }

        model = create_model_from_schema(schema, model_name="Tree")

        tree = {"": {"value": "a", "child": {"value": "b", "child": None}}}
        assert model.model_validate(tree).model_dump() == tree
        with pytest.raises(ValidationError, match="valid string"):
            model.model_validate({"": {"value": "a", "child": {"value": 1}}})
        assert title in str(model.model_json_schema())

    @pytest.mark.parametrize(
        "prop", ["child-node", "my child", "2nd", "caf\u00e9", "cafe\u0301", "\ufb01le"]
    )
    def test_a_property_that_is_not_an_identifier_can_recurse(self, prop: str) -> None:
        schema = {
            "type": "object",
            "properties": {prop: {"$ref": "#/$defs/Node"}},
            "$defs": {"Node": self._tree(None)},
        }

        model = create_model_from_schema(schema, model_name="toolSchema")

        tree = {prop: {"value": "a", "child": {"value": "b", "child": None}}}
        assert model.model_validate(tree).model_dump() == tree

    def test_two_models_with_the_same_unusable_title_stay_apart(self) -> None:
        def node(field: str) -> dict[str, Any]:
            return {
                "title": "My Node",
                "type": "object",
                "properties": {field: {"type": "string"}, "next": {"$ref": f"#/$defs/{field}"}},
            }

        model = create_model_from_schema(
            {
                "type": "object",
                "properties": {"": {"$ref": "#/$defs/a"}, "_": {"$ref": "#/$defs/b"}},
                "$defs": {"a": node("a"), "b": node("b")},
            },
            model_name="Pair",
        )

        model.model_validate({"": {"a": "x", "next": {"a": "y"}}, "_": {"b": "x", "next": {"b": "y"}}})
        with pytest.raises(ValidationError, match="Extra inputs"):
            model.model_validate({"": {"a": "x", "next": {"b": "y"}}})

    def test_a_title_is_kept_as_the_schema_wrote_it(self) -> None:
        model = create_model_from_schema(self._tree("My Tool-Input", ref="#"))

        assert model.__name__ == "My Tool-Input"
        assert model.model_json_schema()["title"] == "My Tool-Input"


class TestBaseModelAttributeNames:
    @pytest.mark.parametrize("name", ["schema", "json", "copy"])
    def test_property_keeps_its_name(self, name: str) -> None:
        schema = {
            "type": "object",
            "title": "ActionRequest",
            "properties": {name: {"type": "string"}},
            "required": [name],
        }
        Model = create_model_from_schema(schema)
        instance = Model(**{name: "value"})

        assert list(Model.model_fields) == [name]
        assert getattr(instance, name) == "value"
        assert instance.model_dump() == {name: "value"}
        assert list(Model.model_json_schema()["properties"]) == [name]

    def test_nested_object_property_keeps_its_name(self) -> None:
        schema = {
            "type": "object",
            "title": "CreateList",
            "properties": {
                "list": {
                    "type": "object",
                    "properties": {"schema": {"type": "string"}},
                    "required": ["schema"],
                }
            },
            "required": ["list"],
        }
        Model = create_model_from_schema(schema)

        dumped = Model(list={"schema": "columns"}).model_dump()
        assert dumped == {"list": {"schema": "columns"}}

    def test_shadowing_property_is_still_validated(self) -> None:
        schema = {
            "type": "object",
            "title": "ActionRequest",
            "properties": {"schema": {"type": "integer"}},
            "required": ["schema"],
        }
        Model = create_model_from_schema(schema)

        with pytest.raises(ValueError, match="schema\n  Field required"):
            Model()
        with pytest.raises(ValueError, match="schema\n  Input should be a valid integer"):
            Model(schema="not a number")

    def test_recursive_defs_keep_shadowing_names(self) -> None:
        # B refers back to A, so it is built incomplete and finished by model_rebuild.
        schema = {
            "type": "object",
            "title": "Root",
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {
                "A": {
                    "type": "object",
                    "properties": {
                        "schema": {"type": "string"},
                        "b": {"$ref": "#/$defs/B"},
                    },
                },
                "B": {
                    "type": "object",
                    "properties": {
                        "json": {"type": "string"},
                        "a": {"$ref": "#/$defs/A"},
                    },
                },
            },
        }
        Model = create_model_from_schema(schema)

        dumped = Model(a={"schema": "s", "b": {"json": "j"}}).model_dump()
        assert dumped["a"]["schema"] == "s"
        assert dumped["a"]["b"]["json"] == "j"


# enrich_descriptions


class TestEnrichDescriptions:
    def test_enriched_description_includes_constraints(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "score": {
                    "type": "integer",
                    "description": "The score value",
                    "minimum": 0,
                    "maximum": 100,
                },
            },
            "required": ["score"],
        }
        Model = create_model_from_schema(schema, enrich_descriptions=True)
        field_info = Model.model_fields["score"]
        assert "Minimum: 0" in field_info.description
        assert "Maximum: 100" in field_info.description
        assert "The score value" in field_info.description

    def test_default_does_not_enrich(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "score": {
                    "type": "integer",
                    "description": "The score value",
                    "minimum": 0,
                },
            },
            "required": ["score"],
        }
        Model = create_model_from_schema(schema, enrich_descriptions=False)
        field_info = Model.model_fields["score"]
        assert field_info.description == "The score value"

    def test_enriched_description_propagates_to_nested(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "properties": {
                        "level": {
                            "type": "integer",
                            "description": "Level",
                            "minimum": 1,
                            "maximum": 10,
                        },
                    },
                    "required": ["level"],
                },
            },
            "required": ["config"],
        }
        Model = create_model_from_schema(schema, enrich_descriptions=True)
        nested_model = Model.model_fields["config"].annotation
        nested_field = nested_model.model_fields["level"]
        assert "Minimum: 1" in nested_field.description
        assert "Maximum: 10" in nested_field.description


# Edge cases


class TestEdgeCases:
    def test_empty_properties(self) -> None:
        schema = {"type": "object", "properties": {}, "required": []}
        Model = create_model_from_schema(schema)
        obj = Model()
        assert obj is not None

    def test_no_properties_key(self) -> None:
        schema = {"type": "object"}
        Model = create_model_from_schema(schema)
        obj = Model()
        assert obj is not None

    def test_unknown_type_raises(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "weird": {"type": "hyperspace"},
            },
            "required": ["weird"],
        }
        with pytest.raises(ValueError, match="Unsupported JSON schema type"):
            create_model_from_schema(schema)


# build_rich_field_description


class TestBuildRichFieldDescription:
    def test_description_only(self) -> None:
        assert build_rich_field_description({"description": "A name"}) == "A name"

    def test_empty_schema(self) -> None:
        assert build_rich_field_description({}) == ""

    def test_format(self) -> None:
        desc = build_rich_field_description({"format": "date-time"})
        assert "Format: date-time" in desc

    def test_enum(self) -> None:
        desc = build_rich_field_description({"enum": ["a", "b"]})
        assert "Allowed values:" in desc
        assert "'a'" in desc
        assert "'b'" in desc

    def test_pattern(self) -> None:
        desc = build_rich_field_description({"pattern": "^[a-z]+$"})
        assert "Pattern: ^[a-z]+$" in desc

    def test_min_max(self) -> None:
        desc = build_rich_field_description({"minimum": 0, "maximum": 100})
        assert "Minimum: 0" in desc
        assert "Maximum: 100" in desc

    def test_min_max_length(self) -> None:
        desc = build_rich_field_description({"minLength": 1, "maxLength": 255})
        assert "Min length: 1" in desc
        assert "Max length: 255" in desc

    def test_examples(self) -> None:
        desc = build_rich_field_description({"examples": ["foo", "bar", "baz", "extra"]})
        assert "Examples:" in desc
        assert "'foo'" in desc
        assert "'baz'" in desc
        assert "'extra'" not in desc

    def test_combined_constraints(self) -> None:
        desc = build_rich_field_description({
            "description": "A score",
            "minimum": 0,
            "maximum": 10,
            "format": "int32",
        })
        assert desc.startswith("A score")
        assert "Minimum: 0" in desc
        assert "Maximum: 10" in desc
        assert "Format: int32" in desc


# Schema transformation functions


class TestResolveRefs:
    def test_basic_ref_resolution(self) -> None:
        schema = {
            "type": "object",
            "properties": {"item": {"$ref": "#/$defs/Item"}},
            "$defs": {
                "Item": {"type": "object", "properties": {"id": {"type": "integer"}}},
            },
        }
        resolved = resolve_refs(schema)
        assert "$ref" not in resolved["properties"]["item"]
        assert resolved["properties"]["item"]["type"] == "object"

    def test_nested_ref_resolution(self) -> None:
        schema = {
            "type": "object",
            "properties": {"wrapper": {"$ref": "#/$defs/Wrapper"}},
            "$defs": {
                "Wrapper": {
                    "type": "object",
                    "properties": {"inner": {"$ref": "#/$defs/Inner"}},
                },
                "Inner": {"type": "string"},
            },
        }
        resolved = resolve_refs(schema)
        wrapper = resolved["properties"]["wrapper"]
        assert wrapper["properties"]["inner"]["type"] == "string"

    def test_missing_ref_raises(self) -> None:
        schema = {
            "properties": {"x": {"$ref": "#/$defs/Missing"}},
            "$defs": {},
        }
        with pytest.raises(KeyError, match="Missing"):
            resolve_refs(schema)

    def test_no_refs_unchanged(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }
        resolved = resolve_refs(schema)
        assert resolved == schema


class TestAllowsAdditionalProperties:
    def test_closed_object_is_not_open(self) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        assert allows_additional_properties(schema) is False

    def test_explicit_false_is_not_open(self) -> None:
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        assert allows_additional_properties(schema) is False

    def test_dict_field_value_schema_is_open(self) -> None:
        class Args(BaseModel):
            headers: dict[str, str]

        schema = Args.model_json_schema()
        assert schema["properties"]["headers"]["additionalProperties"] == {
            "type": "string"
        }
        assert allows_additional_properties(schema) is True

    def test_dict_field_with_any_values_is_open(self) -> None:
        class Args(BaseModel):
            params: dict[str, Any]

        schema = Args.model_json_schema()
        assert schema["properties"]["params"]["additionalProperties"] is True
        assert allows_additional_properties(schema) is True

    def test_optional_dict_field_inside_anyof(self) -> None:
        class Args(BaseModel):
            headers: dict[str, str] | None = None

        assert allows_additional_properties(Args.model_json_schema()) is True

    def test_dict_in_array_items(self) -> None:
        class Args(BaseModel):
            rows: list[dict[str, int]]

        assert allows_additional_properties(Args.model_json_schema()) is True

    def test_dict_behind_a_ref(self) -> None:
        class Inner(BaseModel):
            meta: dict[str, str]

        class Args(BaseModel):
            inner: Inner

        schema = Args.model_json_schema()
        assert "$ref" in schema["properties"]["inner"]
        assert allows_additional_properties(schema) is True

    def test_property_named_additional_properties_is_not_open(self) -> None:
        schema = {
            "type": "object",
            "properties": {"additionalProperties": {"type": "string"}},
            "required": ["additionalProperties"],
        }
        assert allows_additional_properties(schema) is False

    def test_literal_data_is_not_read_as_a_schema(self) -> None:
        data = {"type": "object", "additionalProperties": True}
        schema = {
            "type": "object",
            "properties": {
                "payload": {"type": "string", "default": data, "examples": [data]},
                "kind": {"enum": [data], "const": data},
            },
        }
        assert allows_additional_properties(schema) is False

    def test_property_named_default_is_still_read(self) -> None:
        schema = {
            "type": "object",
            "properties": {"default": {"type": "object", "additionalProperties": True}},
        }
        assert allows_additional_properties(schema) is True

    def test_cyclic_schema_terminates(self) -> None:
        schema: dict[str, Any] = {"type": "object", "properties": {}}
        schema["properties"]["self"] = schema
        assert allows_additional_properties(schema) is False


class TestForceAdditionalPropertiesFalse:
    def test_adds_to_object(self) -> None:
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
        result = force_additional_properties_false(deepcopy(schema))
        assert result["additionalProperties"] is False

    def test_adds_empty_properties_and_required(self) -> None:
        schema = {"type": "object"}
        result = force_additional_properties_false(deepcopy(schema))
        assert result["properties"] == {}
        assert result["required"] == []

    def test_recursive_nested_objects(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "child": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                },
            },
        }
        result = force_additional_properties_false(deepcopy(schema))
        assert result["additionalProperties"] is False
        assert result["properties"]["child"]["additionalProperties"] is False

    def test_does_not_affect_non_objects(self) -> None:
        schema = {"type": "string"}
        result = force_additional_properties_false(deepcopy(schema))
        assert "additionalProperties" not in result


class TestStripUnsupportedFormats:
    def test_removes_email_format(self) -> None:
        schema = {"type": "string", "format": "email"}
        result = strip_unsupported_formats(deepcopy(schema))
        assert "format" not in result

    def test_keeps_date_time(self) -> None:
        schema = {"type": "string", "format": "date-time"}
        result = strip_unsupported_formats(deepcopy(schema))
        assert result["format"] == "date-time"

    def test_keeps_date(self) -> None:
        schema = {"type": "string", "format": "date"}
        result = strip_unsupported_formats(deepcopy(schema))
        assert result["format"] == "date"

    def test_removes_uri_format(self) -> None:
        schema = {"type": "string", "format": "uri"}
        result = strip_unsupported_formats(deepcopy(schema))
        assert "format" not in result

    def test_recursive(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "email": {"type": "string", "format": "email"},
                "created": {"type": "string", "format": "date-time"},
            },
        }
        result = strip_unsupported_formats(deepcopy(schema))
        assert "format" not in result["properties"]["email"]
        assert result["properties"]["created"]["format"] == "date-time"


class TestEnsureTypeInSchemas:
    def test_empty_schema_in_anyof_expands_without_duplicates(self) -> None:
        schema = {"anyOf": [{}, {"type": "string"}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        assert result["anyOf"] == [
            {"type": "number"},
            {"type": "boolean"},
            {"type": "object"},
            {"type": "null"},
            {"type": "string"},
        ]

    def test_empty_schema_in_oneof_expands(self) -> None:
        schema = {"oneOf": [{}, {"type": "integer"}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        assert result["oneOf"] == [
            {"type": "string"},
            {"type": "number"},
            {"type": "boolean"},
            {"type": "object"},
            {"type": "null"},
            {"type": "integer"},
        ]

    def test_optional_any_in_anyof_accepts_scalars(self) -> None:
        schema = {"anyOf": [{}, {"type": "null"}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        assert result["anyOf"] == [
            {"type": "string"},
            {"type": "number"},
            {"type": "boolean"},
            {"type": "object"},
            {"type": "null"},
        ]

    def test_optional_any_in_oneof_accepts_scalars(self) -> None:
        schema = {"oneOf": [{}, {"type": "null"}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        assert result["oneOf"] == [
            {"type": "string"},
            {"type": "number"},
            {"type": "boolean"},
            {"type": "object"},
            {"type": "null"},
        ]

    def test_non_empty_unchanged(self) -> None:
        schema = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        assert result == schema

    def test_nested_schema_without_empty_branch_unchanged(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "a": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "b": {"oneOf": [{"type": "object", "properties": {}}, {"type": "array", "items": {"type": "integer"}}]},
                "c": {},
            },
        }
        result = ensure_type_in_schemas(deepcopy(schema))
        assert result == schema

    def test_empty_schema_skips_type_already_present_with_metadata(self) -> None:
        schema = {"oneOf": [{"type": "string", "description": "d"}, {}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        types = [b["type"] for b in result["oneOf"]]
        assert types == ["string", "number", "boolean", "object", "null"]
        assert result["oneOf"][0] == {"type": "string", "description": "d"}

    def test_multiple_empty_schemas_do_not_duplicate_branches(self) -> None:
        schema = {"anyOf": [{}, {"type": "null"}, {}]}
        result = ensure_type_in_schemas(deepcopy(schema))
        types = [b["type"] for b in result["anyOf"]]
        assert types == ["string", "number", "boolean", "object", "null"]


class TestConvertOneofToAnyof:
    def test_converts_top_level(self) -> None:
        schema = {"oneOf": [{"type": "string"}, {"type": "integer"}]}
        result = convert_oneof_to_anyof(deepcopy(schema))
        assert "oneOf" not in result
        assert "anyOf" in result
        assert len(result["anyOf"]) == 2

    def test_converts_nested(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "value": {"oneOf": [{"type": "string"}, {"type": "number"}]},
            },
        }
        result = convert_oneof_to_anyof(deepcopy(schema))
        assert "anyOf" in result["properties"]["value"]
        assert "oneOf" not in result["properties"]["value"]


class TestEnsureAllPropertiesRequired:
    def test_makes_all_required(self) -> None:
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a"],
        }
        result = ensure_all_properties_required(deepcopy(schema))
        assert set(result["required"]) == {"a", "b"}

    def test_recursive(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "child": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    "required": [],
                },
            },
        }
        result = ensure_all_properties_required(deepcopy(schema))
        assert set(result["properties"]["child"]["required"]) == {"x", "y"}


class TestStripNullFromTypes:
    def test_strips_null_from_anyof(self) -> None:
        schema = {
            "anyOf": [{"type": "string"}, {"type": "null"}],
        }
        result = strip_null_from_types(deepcopy(schema))
        assert "anyOf" not in result
        assert result["type"] == "string"

    def test_strips_null_from_type_array(self) -> None:
        schema = {"type": ["string", "null"]}
        result = strip_null_from_types(deepcopy(schema))
        assert result["type"] == "string"

    def test_multiple_non_null_in_anyof(self) -> None:
        schema = {
            "anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}],
        }
        result = strip_null_from_types(deepcopy(schema))
        assert len(result["anyOf"]) == 2

    def test_no_null_unchanged(self) -> None:
        schema = {"type": "string"}
        result = strip_null_from_types(deepcopy(schema))
        assert result == schema


class TestEndToEndMCPSchema:
    """Realistic MCP tool schema exercising multiple features simultaneously."""

    MCP_SCHEMA: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query",
                "minLength": 1,
                "maxLength": 500,
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum results",
                "minimum": 1,
                "maximum": 100,
            },
            "format": {
                "type": "string",
                "enum": ["json", "csv", "xml"],
                "description": "Output format",
            },
            "filters": {
                "type": "object",
                "properties": {
                    "date_from": {"type": "string", "format": "date"},
                    "date_to": {"type": "string", "format": "date"},
                    "categories": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["date_from"],
            },
            "sort_order": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
        },
        "required": ["query", "format", "filters"],
    }

    def test_model_creation(self) -> None:
        Model = create_model_from_schema(self.MCP_SCHEMA)
        assert Model is not None
        assert issubclass(Model, BaseModel)

    def test_valid_input_accepted(self) -> None:
        Model = create_model_from_schema(self.MCP_SCHEMA)
        obj = Model(
            query="test search",
            format="json",
            filters={"date_from": "2025-01-01"},
        )
        assert obj.query == "test search"
        assert obj.format == "json"

    def test_invalid_enum_rejected(self) -> None:
        Model = create_model_from_schema(self.MCP_SCHEMA)
        with pytest.raises(Exception):
            Model(
                query="test",
                format="yaml",
                filters={"date_from": "2025-01-01"},
            )

    def test_model_name_for_mcp_tool(self) -> None:
        Model = create_model_from_schema(
            self.MCP_SCHEMA, model_name="search_toolSchema"
        )
        assert Model.__name__ == "search_toolSchema"

    def test_enriched_descriptions_for_mcp(self) -> None:
        Model = create_model_from_schema(
            self.MCP_SCHEMA, enrich_descriptions=True
        )
        query_field = Model.model_fields["query"]
        assert "Min length: 1" in query_field.description
        assert "Max length: 500" in query_field.description

        max_results_field = Model.model_fields["max_results"]
        assert "Minimum: 1" in max_results_field.description
        assert "Maximum: 100" in max_results_field.description

        format_field = Model.model_fields["format"]
        assert "Allowed values:" in format_field.description

    def test_optional_fields_accept_none(self) -> None:
        Model = create_model_from_schema(self.MCP_SCHEMA)
        obj = Model(
            query="test",
            format="csv",
            filters={"date_from": "2025-01-01"},
            max_results=None,
            sort_order=None,
        )
        assert obj.max_results is None
        assert obj.sort_order is None

    def test_nested_filters_validated(self) -> None:
        Model = create_model_from_schema(self.MCP_SCHEMA)
        obj = Model(
            query="test",
            format="xml",
            filters={
                "date_from": "2025-01-01",
                "date_to": "2025-12-31",
                "categories": ["news", "tech"],
            },
        )
        assert obj.filters.date_from == datetime.date(2025, 1, 1)
        assert obj.filters.categories == ["news", "tech"]


# Recursive / circular $ref schemas (GH-5490)

RECURSIVE_NODE_SCHEMA: dict = {
    "$defs": {
        "Node": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "children": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/Node"},
                },
            },
            "required": ["name"],
        }
    },
    "$ref": "#/$defs/Node",
}

MUTUAL_RECURSION_SCHEMA: dict = {
    "$defs": {
        "A": {
            "type": "object",
            "properties": {
                "val": {"type": "string"},
                "b": {"$ref": "#/$defs/B"},
            },
            "required": ["val"],
        },
        "B": {
            "type": "object",
            "properties": {
                "val": {"type": "integer"},
                "a": {"$ref": "#/$defs/A"},
            },
            "required": ["val"],
        },
    },
    "$ref": "#/$defs/A",
}


class TestResolveRefsRecursive:
    def test_circular_ref_preserves_type(self) -> None:
        from crewai.utilities.pydantic_schema_utils import resolve_refs

        resolved = resolve_refs(deepcopy(RECURSIVE_NODE_SCHEMA))
        items = resolved["properties"]["children"]["items"]
        assert items != {}, "Circular ref should not degrade to {}"
        assert items.get("type") == "object"

    def test_non_recursive_schema_still_resolves(self) -> None:
        from crewai.utilities.pydantic_schema_utils import resolve_refs

        schema = {
            "$defs": {"Foo": {"type": "object", "properties": {"x": {"type": "integer"}}}},
            "$ref": "#/$defs/Foo",
        }
        resolved = resolve_refs(schema)
        assert resolved["properties"]["x"]["type"] == "integer"


class TestSanitizeStrictSchemas:
    def test_openai_strict_preserves_property_named_title(self) -> None:
        from crewai.utilities.pydantic_schema_utils import sanitize_tool_params_for_openai_strict

        schema = {
            "type": "object",
            "properties": {
                "title": {"title": "Title", "type": "string"},
                "url": {"title": "Url", "type": "string"},
            },
            "required": ["title", "url"],
        }

        san = sanitize_tool_params_for_openai_strict(deepcopy(schema))

        assert "title" in san["properties"]
        assert set(san["required"]) == set(san["properties"].keys())
        assert "title" not in san["properties"]["title"]

    def test_openai_strict_preserves_nested_property_named_title(self) -> None:
        from crewai.utilities.pydantic_schema_utils import sanitize_tool_params_for_openai_strict

        schema = {
            "type": "object",
            "properties": {
                "payload": {
                    "type": "object",
                    "properties": {
                        "title": {"title": "Nested Title", "type": "string"},
                    },
                    "required": ["title"],
                },
            },
            "required": ["payload"],
        }

        san = sanitize_tool_params_for_openai_strict(deepcopy(schema))
        payload = san["properties"]["payload"]

        assert "title" in payload["properties"]
        assert payload["required"] == ["title"]
        assert "title" not in payload["properties"]["title"]

    def test_anthropic_strict_preserves_recursive_type(self) -> None:
        from crewai.utilities.pydantic_schema_utils import sanitize_tool_params_for_anthropic_strict

        san = sanitize_tool_params_for_anthropic_strict(deepcopy(RECURSIVE_NODE_SCHEMA))
        items = san["properties"]["children"]["items"]
        assert items != {}
        assert items.get("type") == "object"

    def test_openai_strict_preserves_recursive_type(self) -> None:
        from crewai.utilities.pydantic_schema_utils import sanitize_tool_params_for_openai_strict

        san = sanitize_tool_params_for_openai_strict(deepcopy(RECURSIVE_NODE_SCHEMA))
        items = san["properties"]["children"]["items"]
        assert items != {}
        assert items.get("type") == "object"

    def test_openai_strict_optional_any_field_accepts_scalars(self) -> None:
        from crewai.utilities.pydantic_schema_utils import sanitize_tool_params_for_openai_strict

        class Args(BaseModel):
            value: Any | None = None

        san = sanitize_tool_params_for_openai_strict(Args.model_json_schema())
        branches = san["properties"]["value"]["anyOf"]

        assert all("type" in branch for branch in branches)
        assert [branch["type"] for branch in branches] == [
            "string",
            "number",
            "boolean",
            "object",
            "null",
        ]


class TestCreateModelFromSchemaRecursive:
    def test_model_creation_succeeds(self) -> None:
        model = create_model_from_schema(deepcopy(RECURSIVE_NODE_SCHEMA), model_name="Node")
        assert model is not None
        assert model.__name__ == "Node"

    def test_model_accepts_valid_recursive_data(self) -> None:
        model = create_model_from_schema(deepcopy(RECURSIVE_NODE_SCHEMA), model_name="Node")
        instance = model(name="root", children=[{"name": "child", "children": []}])
        assert instance.name == "root"
        assert len(instance.children) == 1

    def test_model_rejects_missing_required_field(self) -> None:
        import pytest

        model = create_model_from_schema(deepcopy(RECURSIVE_NODE_SCHEMA), model_name="Node")
        with pytest.raises(Exception):
            model(children=[])

    def test_mutual_recursion_schema(self) -> None:
        model = create_model_from_schema(deepcopy(MUTUAL_RECURSION_SCHEMA), model_name="A")
        instance = model(val="hello", b={"val": 42})
        assert instance.val == "hello"


class TestLeadingUnderscorePropertyNames:
    """Some MCP servers add properties such as ``_rationale`` to every tool.

    Pydantic refuses field names with a leading underscore, so these schemas
    used to fail to build, and tools fell back to an empty argument schema.
    """

    SCHEMA: dict[str, Any] = {
        "type": "object",
        "title": "EnrichSchema",
        "properties": {
            "domain": {"type": "string", "description": "Company domain"},
            "_rationale": {"type": "string", "description": "Why this tool"},
            "_model": {"type": "string"},
        },
        "required": ["domain"],
    }

    def test_schema_keeps_the_original_property_names(self) -> None:
        model = create_model_from_schema(deepcopy(self.SCHEMA))
        schema = model.model_json_schema()
        assert list(schema["properties"]) == ["domain", "_rationale", "_model"]
        assert schema["properties"]["_rationale"]["description"] == "Why this tool"
        assert schema["required"] == ["domain"]

    def test_validates_and_dumps_with_the_original_names(self) -> None:
        model = create_model_from_schema(deepcopy(self.SCHEMA))
        instance = model.model_validate(
            {"domain": "example.com", "_rationale": "enrich a company"}
        )
        assert instance.rationale == "enrich a company"  # type: ignore[attr-defined]
        assert instance.model_dump() == {
            "domain": "example.com",
            "_rationale": "enrich a company",
            "_model": None,
        }

    def test_accepts_the_python_field_name_too(self) -> None:
        model = create_model_from_schema(deepcopy(self.SCHEMA))
        instance = model.model_validate({"domain": "example.com", "rationale": "x"})
        assert instance.model_dump()["_rationale"] == "x"

    def test_required_underscore_property(self) -> None:
        schema = {**deepcopy(self.SCHEMA), "required": ["domain", "_rationale"]}
        model = create_model_from_schema(schema)
        assert model.model_json_schema()["required"] == ["domain", "_rationale"]
        with pytest.raises(Exception):
            model.model_validate({"domain": "example.com"})

    def test_name_taken_by_another_property(self) -> None:
        model = create_model_from_schema(
            {
                "type": "object",
                "properties": {"id": {"type": "string"}, "_id": {"type": "string"}},
            }
        )
        instance = model.model_validate({"id": "a", "_id": "b"})
        assert instance.model_dump() == {"id": "a", "_id": "b"}
        assert list(model.model_json_schema()["properties"]) == ["id", "_id"]

    def test_nested_object_with_underscore_property(self) -> None:
        model = create_model_from_schema(
            {
                "type": "object",
                "properties": {
                    "meta": {
                        "type": "object",
                        "properties": {"_trace": {"type": "string"}},
                    }
                },
            }
        )
        instance = model.model_validate({"meta": {"_trace": "t-1"}})
        assert instance.model_dump() == {"meta": {"_trace": "t-1"}}

    def test_caller_config_is_kept_and_aliases_are_honoured(self) -> None:
        from pydantic import ConfigDict

        model = create_model_from_schema(
            deepcopy(self.SCHEMA),
            __config__=ConfigDict(extra="ignore", serialize_by_alias=False),
        )
        assert model.model_config["extra"] == "ignore"
        # A caller asking not to serialize by alias would get "rationale" back,
        # a name the schema never had, so the alias settings win.
        assert model.model_config["serialize_by_alias"] is True
        instance = model.model_validate(
            {"domain": "example.com", "_rationale": "x", "unknown": 1}
        )
        assert instance.model_dump()["_rationale"] == "x"

    def test_schemas_without_underscores_are_unchanged(self) -> None:
        model = create_model_from_schema(
            {"type": "object", "properties": {"query": {"type": "string"}}}
        )
        assert "serialize_by_alias" not in model.model_config
        assert model.model_fields["query"].alias is None

    def test_tool_receives_the_original_names(self) -> None:
        from crewai.tools import BaseTool
        from crewai.utilities.agent_utils import convert_tools_to_openai_schema

        received: dict[str, Any] = {}

        class EnrichTool(BaseTool):
            name: str = "enrich"
            description: str = "Enrich a company."

            def _run(self, **kwargs: Any) -> str:
                received.update(kwargs)
                return "ok"

        tool = EnrichTool(args_schema=create_model_from_schema(deepcopy(self.SCHEMA)))
        tool.run(domain="example.com", _rationale="enrich a company")
        assert received["_rationale"] == "enrich a company"
        assert "rationale" not in received

        schemas, _, _ = convert_tools_to_openai_schema([tool])
        properties = schemas[0]["function"]["parameters"]["properties"]
        assert {"domain", "_rationale", "_model"} <= set(properties)


class TestSchemaLiteralDataPreserved:
    """const/default/enum/example/examples hold literal data, not subschemas."""

    def test_strict_sanitizer_leaves_const_and_enum_literals(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "payload": {
                    "type": "object",
                    "properties": {"kind": {"type": "string"}},
                    "const": {
                        "title": "keep-me",
                        "type": "object",
                        "format": "email",
                    },
                    "enum": [{"type": "object", "oneOf": [1]}],
                },
                # A property named like a data key is still a schema.
                "default": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                },
            },
        }
        out = sanitize_tool_params_for_openai_strict(deepcopy(schema))
        payload = out["properties"]["payload"]
        assert payload["const"] == {
            "title": "keep-me",
            "type": "object",
            "format": "email",
        }
        assert payload["enum"] == [{"type": "object", "oneOf": [1]}]
        assert out["properties"]["default"]["additionalProperties"] is False
        assert out["properties"]["default"]["required"] == ["x"]

    def test_model_description_leaves_default_literal(self) -> None:
        from pydantic import Field

        class WithDefault(BaseModel):
            cfg: dict[str, Any] = Field(
                default={"type": "object", "format": "uuid", "title": "keep"}
            )

        schema = generate_model_description(WithDefault)["json_schema"]["schema"]
        assert schema["properties"]["cfg"]["default"] == {
            "type": "object",
            "format": "uuid",
            "title": "keep",
        }

    def test_resolve_refs_leaves_ref_shaped_literals(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "payload": {
                    "type": "object",
                    "default": {"$ref": "#/$defs/Thing"},
                },
                "thing": {"$ref": "#/$defs/Thing"},
            },
            "$defs": {"Thing": {"type": "string"}},
        }
        resolved = resolve_refs(deepcopy(schema))
        assert resolved["properties"]["payload"]["default"] == {
            "$ref": "#/$defs/Thing"
        }
        assert resolved["properties"]["thing"] == {"type": "string"}

    def test_walkers_leave_example_literal(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "payload": {
                    "type": "object",
                    "properties": {"kind": {"type": "string"}},
                    "example": {
                        "title": "keep-me",
                        "type": "object",
                        "format": "email",
                    },
                },
                # A property named "example" is still a schema.
                "example": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                },
            },
        }
        out = force_additional_properties_false(deepcopy(schema))
        assert out["properties"]["payload"]["example"] == {
            "title": "keep-me",
            "type": "object",
            "format": "email",
        }
        assert out["properties"]["example"]["additionalProperties"] is False

    def test_resolve_refs_leaves_ref_shaped_example(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "payload": {
                    "type": "object",
                    "example": {"$ref": "#/$defs/Thing"},
                },
            },
            "$defs": {"Thing": {"type": "string"}},
        }
        resolved = resolve_refs(deepcopy(schema))
        assert resolved["properties"]["payload"]["example"] == {
            "$ref": "#/$defs/Thing"
        }
