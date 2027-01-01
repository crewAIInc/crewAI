"""Consolidation must not remove old memories before their replacement is stored."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from crewai.memory.analyze import ConsolidationAction, ConsolidationPlan
from crewai.memory.encoding_flow import EncodingFlow
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory


def _memory_with_two_records(tmp_path: Path) -> tuple[Memory, LanceDBStorage]:
    """Return a memory whose LLM deletes "stale", updates "kept" and inserts."""
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    storage.save(
        [
            MemoryRecord(id="stale", content="old address", embedding=[1.0, 0.0]),
            MemoryRecord(id="kept", content="old phone", embedding=[1.0, 0.0]),
        ]
    )
    llm = MagicMock()
    llm.supports_function_calling.return_value = True
    llm.call.return_value = ConsolidationPlan(
        actions=[
            ConsolidationAction(action="delete", record_id="stale"),
            ConsolidationAction(
                action="update", record_id="kept", new_content="new phone"
            ),
        ],
        insert_new=True,
    )
    memory = Memory(
        storage=storage, llm=llm, embedder=lambda texts: [[1.0, 0.0] for _ in texts]
    )
    return memory, storage


def _contents(storage: LanceDBStorage) -> list[str]:
    return sorted(record.content for record in storage.list_records())


def _remember(memory: Memory, content: str) -> None:
    memory.remember(content, scope="/", categories=[], importance=0.5)


def test_consolidation_replaces_the_old_record(tmp_path: Path) -> None:
    memory, storage = _memory_with_two_records(tmp_path)

    _remember(memory, "new address")

    assert _contents(storage) == ["new address", "new phone"]


@pytest.mark.parametrize("failing_write", ["update", "save"])
def test_failed_write_keeps_the_record_to_delete(
    tmp_path: Path, failing_write: str
) -> None:
    memory, storage = _memory_with_two_records(tmp_path)

    with (
        patch.object(storage, failing_write, side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        _remember(memory, "new address")

    assert "old address" in _contents(storage)


def test_content_rejected_by_storage_keeps_the_record_to_delete(
    tmp_path: Path,
) -> None:
    memory, storage = _memory_with_two_records(tmp_path)

    with pytest.raises(UnicodeEncodeError):
        _remember(memory, "new address \ud83d")

    assert "old address" in _contents(storage)


def test_failed_delete_is_reported_and_keeps_the_new_record(tmp_path: Path) -> None:
    memory, storage = _memory_with_two_records(tmp_path)

    with (
        patch.object(storage, "delete", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        _remember(memory, "new address")

    assert _contents(storage) == ["new address", "new phone", "old address"]


@pytest.mark.parametrize("contents", [["new address"], ["new address", "new city"]])
def test_retry_after_failed_delete_does_not_store_duplicates(
    tmp_path: Path, contents: list[str]
) -> None:
    memory, storage = _memory_with_two_records(tmp_path)
    memory._config.batch_dedup_threshold = 2.0  # keep both items of the batch
    flow = EncodingFlow(
        storage=storage,
        llm=memory._llm,
        embedder=memory._embedder,
        config=memory._config,
    )
    items = [
        {"content": content, "scope": "/", "categories": [], "importance": 0.5}
        for content in contents
    ]

    with (
        patch.object(storage, "delete", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        flow.kickoff(inputs={"items": items})
    stored_ids = [item.result_record.id for item in flow.state.items]

    flow.execute_plans()

    assert _contents(storage) == sorted([*contents, "new phone"])
    assert [item.result_record.id for item in flow.state.items] == stored_ids
    assert flow.state.records_inserted == len(contents)
    assert flow.state.records_deleted == 1


@pytest.mark.parametrize("failing_write", ["update", "save"])
def test_retry_after_failed_write_completes_the_plan(
    tmp_path: Path, failing_write: str
) -> None:
    memory, storage = _memory_with_two_records(tmp_path)
    flow = EncodingFlow(
        storage=storage,
        llm=memory._llm,
        embedder=memory._embedder,
        config=memory._config,
    )
    item = {"content": "new address", "scope": "/", "categories": [], "importance": 0.5}

    with (
        patch.object(storage, failing_write, side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        flow.kickoff(inputs={"items": [item]})

    flow.execute_plans()

    assert _contents(storage) == ["new address", "new phone"]
    assert flow.state.records_inserted == 1


@pytest.mark.parametrize("landed", [0, 1, 2])
def test_retry_after_lost_save_acknowledgement_does_not_store_duplicates(
    tmp_path: Path, landed: int
) -> None:
    """save() can raise after none, some or all of its records were written."""
    memory, storage = _memory_with_two_records(tmp_path)
    memory._config.batch_dedup_threshold = 2.0  # keep both items of the batch
    flow = EncodingFlow(
        storage=storage,
        llm=memory._llm,
        embedder=memory._embedder,
        config=memory._config,
    )
    contents = ["new address", "new city"]
    items = [
        {"content": content, "scope": "/", "categories": [], "importance": 0.5}
        for content in contents
    ]
    save = storage.save

    def save_then_raise(records: list[MemoryRecord]) -> None:
        save(records[:landed])
        raise OSError("disk full")

    with (
        patch.object(storage, "save", side_effect=save_then_raise),
        pytest.raises(OSError, match="disk full"),
    ):
        flow.kickoff(inputs={"items": items})

    # The outcome is unknown, so nothing is reported as stored or deleted yet.
    assert flow.state.records_inserted == 0
    assert "old address" in _contents(storage)

    flow.execute_plans()

    assert _contents(storage) == ["new address", "new city", "new phone"]
    stored_ids = {record.id for record in storage.list_records()} - {"kept"}
    assert {item.result_record.id for item in flow.state.items} == stored_ids
    assert flow.state.records_inserted == 2
    assert flow.state.records_deleted == 1


def test_retry_keeps_the_record_id_over_several_failed_saves(tmp_path: Path) -> None:
    memory, storage = _memory_with_two_records(tmp_path)
    flow = EncodingFlow(
        storage=storage,
        llm=memory._llm,
        embedder=memory._embedder,
        config=memory._config,
    )
    item = {"content": "new address", "scope": "/", "categories": [], "importance": 0.5}
    save = storage.save

    def save_then_raise(records: list[MemoryRecord]) -> None:
        save(records)
        raise OSError("disk full")

    with patch.object(storage, "save", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            flow.kickoff(inputs={"items": [item]})
    with patch.object(storage, "save", side_effect=save_then_raise):
        with pytest.raises(OSError, match="disk full"):
            flow.execute_plans()

    flow.execute_plans()

    assert _contents(storage) == ["new address", "new phone"]
    assert flow.state.records_inserted == 1


@pytest.mark.parametrize("failing_write", ["save", "delete"])
def test_new_run_does_not_reuse_the_outcome_of_a_failed_run(
    tmp_path: Path, failing_write: str
) -> None:
    """The new plan may replace the record that the failed run left behind."""
    memory, storage = _memory_with_two_records(tmp_path)
    flow = EncodingFlow(
        storage=storage,
        llm=memory._llm,
        embedder=memory._embedder,
        config=memory._config,
    )
    item = {"content": "new address", "scope": "/", "categories": [], "importance": 0.5}
    write = getattr(storage, failing_write)

    def write_then_raise(*args: object, **kwargs: object) -> None:
        write(*args, **kwargs)
        raise OSError("disk full")

    with (
        patch.object(storage, failing_write, side_effect=write_then_raise),
        pytest.raises(OSError, match="disk full"),
    ):
        flow.kickoff(inputs={"items": [item]})
    left_behind = [r.id for r in storage.list_records() if r.content == "new address"]
    assert len(left_behind) == 1
    memory._llm.call.return_value = ConsolidationPlan(
        actions=[ConsolidationAction(action="delete", record_id=left_behind[0])],
        insert_new=True,
    )

    flow.kickoff()

    assert _contents(storage).count("new address") == 1


def test_all_records_are_deleted_without_an_insert(tmp_path: Path) -> None:
    memory, storage = _memory_with_two_records(tmp_path)
    memory._llm.call.return_value = ConsolidationPlan(
        actions=[
            ConsolidationAction(action="delete", record_id="stale"),
            ConsolidationAction(action="delete", record_id="kept"),
        ],
        insert_new=False,
    )

    _remember(memory, "outdated")

    assert _contents(storage) == []
