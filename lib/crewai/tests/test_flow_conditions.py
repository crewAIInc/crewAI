"""Regression tests for empty Flow DSL conditions.

``or_()`` built a condition that could never fire and ``and_()`` one that
is vacuously satisfied (``all([])`` is True in the runtime evaluator), so
both must be rejected where they are written. Blank trigger labels are
likewise un-emittable events.
"""

import pytest

from crewai.flow.dsl._conditions import _to_definition_condition, and_, or_


def test_or_with_no_triggers_rejected() -> None:
    with pytest.raises(ValueError, match="at least one trigger"):
        or_()


def test_and_with_no_triggers_rejected() -> None:
    with pytest.raises(ValueError, match="at least one trigger"):
        and_()


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_trigger_label_rejected(blank: str) -> None:
    with pytest.raises(ValueError, match="Invalid condition"):
        or_(blank)
    with pytest.raises(ValueError, match="Invalid condition"):
        and_("step_a", blank)


def test_nested_empty_condition_dict_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid condition"):
        or_({"type": "AND", "conditions": []})  # type: ignore[arg-type]


def test_valid_conditions_still_build() -> None:
    assert or_("step_a", "step_b") == {
        "type": "OR",
        "conditions": ["step_a", "step_b"],
    }
    assert _to_definition_condition(and_("step_a", or_("step_b"))) == {
        "and": ["step_a", {"or": ["step_b"]}]
    }
