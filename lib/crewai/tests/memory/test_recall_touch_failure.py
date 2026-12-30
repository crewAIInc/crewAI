"""Access-time bookkeeping must not turn a successful recall into a failure."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory


@pytest.fixture
def stored_memory(tmp_path: Path) -> tuple[Memory, LanceDBStorage, MemoryRecord]:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=4, compact_every=0)
    vector = [0.1, 0.2, 0.3, 0.4]
    record = MemoryRecord(content="a useful fact", embedding=vector)
    storage.save([record])
    memory = Memory(
        storage=storage, llm=Mock(), embedder=lambda texts: [vector for _ in texts]
    )
    return memory, storage, record


@pytest.mark.parametrize("touch_fails", [False, True], ids=["success", "touch-failure"])
def test_recall_completes_even_if_touch_fails(
    stored_memory: tuple[Memory, LanceDBStorage, MemoryRecord], touch_fails: bool
) -> None:
    memory, storage, record = stored_memory
    with (
        patch.object(
            storage,
            "touch_records",
            side_effect=RuntimeError("write unavailable") if touch_fails else None,
        ) as touch,
        patch("crewai.memory.unified_memory.crewai_event_bus.emit") as emit,
    ):
        matches = memory.recall("useful fact", depth="shallow")

    assert [match.record.id for match in matches] == [record.id]
    assert matches[0].record.content == record.content
    touch.assert_called_once_with([record.id])
    events = [call.args[1] for call in emit.call_args_list]
    assert [event.type for event in events] == [
        "memory_query_started",
        "memory_query_completed",
    ]
    assert events[-1].results == matches
    assert storage.get_record(record.id).content == record.content


def test_recall_still_propagates_search_failure(
    stored_memory: tuple[Memory, LanceDBStorage, MemoryRecord],
) -> None:
    memory, storage, _ = stored_memory
    error = RuntimeError("search unavailable")
    with (
        patch.object(storage, "search", side_effect=error),
        patch.object(storage, "touch_records") as touch,
        patch("crewai.memory.unified_memory.crewai_event_bus.emit") as emit,
    ):
        with pytest.raises(RuntimeError) as raised:
            memory.recall("useful fact", depth="shallow")

    assert raised.value is error
    touch.assert_not_called()
    events = [call.args[1] for call in emit.call_args_list]
    assert [event.type for event in events] == [
        "memory_query_started",
        "memory_query_failed",
    ]
    assert events[-1].error == str(error)


def test_empty_recall_does_not_touch_records(
    stored_memory: tuple[Memory, LanceDBStorage, MemoryRecord],
) -> None:
    memory, storage, _ = stored_memory
    with patch.object(storage, "touch_records") as touch:
        assert memory.recall("useful fact", scope="/missing", depth="shallow") == []
    touch.assert_not_called()
