"""One caller's edits to fallback analyses must not affect later calls."""

from unittest.mock import Mock

import crewai.memory.analyze as analyze
import pytest
from crewai.memory.types import MemoryRecord


@pytest.fixture
def failing_llm() -> Mock:
    llm = Mock()
    llm.supports_function_calling.return_value = False
    llm.call.side_effect = RuntimeError("model unavailable")
    return llm


def test_save_fallback_is_independent(
    failing_llm: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        analyze, "_SAVE_DEFAULTS", analyze._SAVE_DEFAULTS.model_copy(deep=True)
    )
    first = analyze.analyze_for_save("first", [], [], failing_llm)
    first.categories.append("private-tag")
    first.extracted_metadata.entities.append("private-entity")
    second = analyze.analyze_for_save("second", [], [], failing_llm)
    assert second.categories == []
    assert second.extracted_metadata.entities == []
    assert first is not second


def test_consolidation_fallback_is_independent(
    failing_llm: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        analyze,
        "_CONSOLIDATION_DEFAULT",
        analyze._CONSOLIDATION_DEFAULT.model_copy(deep=True),
    )
    records = [MemoryRecord(content="stored fact")]
    first = analyze.analyze_for_consolidation("first", records, failing_llm)
    first.insert_new = False
    first.actions.append(
        analyze.ConsolidationAction(action="delete", record_id=records[0].id)
    )
    second = analyze.analyze_for_consolidation("second", records, failing_llm)
    assert second.insert_new is True
    assert second.actions == []
    assert first is not second
