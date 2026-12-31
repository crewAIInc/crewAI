"""Tests for comparing two persisted flow states."""

from __future__ import annotations

import json
from typing import Any

from crewai_core.flow_state_diff import FlowStateChange, compare_flow_states


def _changes(before: dict[Any, Any], after: dict[Any, Any]) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = compare_flow_states(before, after).to_dict()[
        "changes"
    ]
    return changes


def test_identical_states_have_no_changes() -> None:
    state = {"id": "f", "counter": 1, "nested": {"items": [1, 2], "flag": None}}

    diff = compare_flow_states(state, json.loads(json.dumps(state)))

    assert diff.identical
    assert diff.changes == ()
    assert diff.to_dict() == {"identical": True, "changes": []}
    assert diff.render_text() == "No differences."


def test_added_and_removed_keys_carry_only_the_side_that_had_them() -> None:
    diff = compare_flow_states(
        {"id": "f", "draft": "v1"}, {"id": "f", "result": "done"}
    )

    assert not diff.identical
    assert diff.to_dict() == {
        "identical": False,
        "changes": [
            {"path": ["draft"], "kind": "removed", "before": "v1"},
            {"path": ["result"], "kind": "added", "after": "done"},
        ],
    }


def test_nested_changes_carry_the_full_path() -> None:
    before = {"a": {"b": {"c": 1, "keep": True}, "x": 1}}
    after = {"a": {"b": {"c": 2, "keep": True}, "x": 1}}

    assert _changes(before, after) == [
        {"path": ["a", "b", "c"], "kind": "changed", "before": 1, "after": 2}
    ]


def test_nested_additions_and_removals_report_the_subtree() -> None:
    before = {"a": {"gone": {"deep": 1}, "same": 0}}
    after = {"a": {"new": {"deep": 2}, "same": 0}}

    assert _changes(before, after) == [
        {"path": ["a", "gone"], "kind": "removed", "before": {"deep": 1}},
        {"path": ["a", "new"], "kind": "added", "after": {"deep": 2}},
    ]


def test_lists_are_compared_as_whole_values() -> None:
    before = {"items": [1, 2, 3], "rows": [{"k": 1}], "same": ["a"]}
    after = {"items": [1, 2, 4], "rows": [{"k": 2}], "same": ["a"]}

    assert _changes(before, after) == [
        {
            "path": ["items"],
            "kind": "changed",
            "before": [1, 2, 3],
            "after": [1, 2, 4],
        },
        {
            "path": ["rows"],
            "kind": "changed",
            "before": [{"k": 1}],
            "after": [{"k": 2}],
        },
    ]


def test_absent_key_differs_from_key_set_to_none() -> None:
    assert _changes({"a": None}, {}) == [
        {"path": ["a"], "kind": "removed", "before": None}
    ]
    assert _changes({}, {"a": None}) == [
        {"path": ["a"], "kind": "added", "after": None}
    ]
    assert _changes({"a": None}, {"a": None}) == []
    assert _changes({"a": None}, {"a": 0}) == [
        {"path": ["a"], "kind": "changed", "before": None, "after": 0}
    ]


def test_values_compare_by_json_type_as_well_as_value() -> None:
    assert _changes({"a": 1}, {"a": 1}) == []
    assert _changes({"a": 1}, {"a": True}) == [
        {"path": ["a"], "kind": "changed", "before": 1, "after": True}
    ]
    assert _changes({"a": 1}, {"a": 1.0}) == [
        {"path": ["a"], "kind": "changed", "before": 1, "after": 1.0}
    ]
    assert _changes({"a": "1"}, {"a": 1}) == [
        {"path": ["a"], "kind": "changed", "before": "1", "after": 1}
    ]


def test_dict_replaced_by_another_type_is_one_change() -> None:
    assert _changes({"a": {"b": 1}}, {"a": [1]}) == [
        {"path": ["a"], "kind": "changed", "before": {"b": 1}, "after": [1]}
    ]
    assert _changes({"a": 1}, {"a": {"b": 1}}) == [
        {"path": ["a"], "kind": "changed", "before": 1, "after": {"b": 1}}
    ]


def test_changes_are_sorted_by_path_whatever_the_key_order() -> None:
    before = {"z": 1, "m": {"b": 1, "a": 1}, "a": 1}
    after = {"a": 2, "m": {"a": 2, "b": 2}, "z": 2}

    diff = compare_flow_states(before, after)

    assert [change.path for change in diff.changes] == [
        ("a",),
        ("m", "a"),
        ("m", "b"),
        ("z",),
    ]
    shuffled = dict(reversed(list(before.items())))
    assert compare_flow_states(shuffled, after) == diff


def test_non_string_keys_are_compared_by_their_text() -> None:
    assert _changes({1: "a", "b": 1}, {1: "b", "b": 1}) == [
        {"path": ["1"], "kind": "changed", "before": "a", "after": "b"}
    ]


def test_to_dict_round_trips_through_json() -> None:
    diff = compare_flow_states({"a": {"b": [1, None]}}, {"a": {"b": [1]}, "c": None})

    assert json.loads(json.dumps(diff.to_dict())) == diff.to_dict()


def test_render_text_marks_each_kind_and_keeps_values_short() -> None:
    diff = compare_flow_states(
        {"removed": None, "changed": "old", "long": "x" * 200},
        {"added": [1, 2], "changed": "new", "long": "y" * 200},
    )

    lines = diff.render_text().splitlines()

    assert lines[0] == "+ added: [1, 2]"
    assert lines[1] == '~ changed: "old" -> "new"'
    assert lines[2].startswith('~ long: "xxx')
    before_preview, after_preview = lines[2].removeprefix("~ long: ").split(" -> ")
    assert before_preview.endswith("...") and len(before_preview) == 80
    assert after_preview.endswith("...") and len(after_preview) == 80
    assert lines[3] == "- removed: null"


def test_change_exposes_a_dotted_path() -> None:
    assert FlowStateChange(("a", "b"), "added", after=1).dotted_path == "a.b"


def test_text_distinguishes_literal_dots_from_nested_keys() -> None:
    diff = compare_flow_states({}, {"a.b": 1})
    nested = compare_flow_states({"a": {}}, {"a": {"b": 1}})

    assert diff.render_text() == '+ ["a.b"]: 1'
    assert nested.render_text() == "+ a.b: 1"
    assert diff.to_dict()["changes"][0]["path"] == ["a.b"]


def test_text_keeps_empty_and_multiline_keys_on_one_line_per_change() -> None:
    diff = compare_flow_states({"a": {}}, {"a": {"": 1, "b\nc": 2, '["x"]': 3}})

    assert diff.render_text().splitlines() == [
        '+ a[""]: 1',
        r'+ a["[\"x\"]"]: 3',
        r'+ a["b\nc"]: 2',
    ]
