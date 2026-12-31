"""Regression tests for preserving stored memories when an update is invalid."""

from datetime import datetime
from pathlib import Path

from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
import pytest


@pytest.mark.parametrize(
    "invalid_value",
    [datetime(2026, 1, 1), {"tag"}],
    ids=["datetime", "set"],
)
def test_update_serialization_failure_preserves_existing_record(
    tmp_path: Path, invalid_value: object
) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    original = MemoryRecord(
        content="original content",
        scope="/notes",
        metadata={"version": 1},
        embedding=[1.0, 0.0],
    )
    storage.save([original])
    replacement = original.model_copy(
        update={"content": "replacement content", "metadata": {"value": invalid_value}}
    )

    with pytest.raises(TypeError, match="not JSON serializable"):
        storage.update(replacement)

    assert storage.get_record(original.id) == original
    assert storage.count() == 1


def test_update_replaces_existing_record(tmp_path: Path) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    original = MemoryRecord(content="original content", embedding=[1.0, 0.0])
    storage.save([original])
    replacement = original.model_copy(
        update={"content": "replacement content", "metadata": {"version": 2}}
    )

    storage.update(replacement)

    assert storage.get_record(original.id) == replacement
    assert storage.count() == 1


@pytest.mark.parametrize(
    "invalid",
    [{"content": "cut emoji \ud83d"}, {"embedding": [float("nan"), 1.0]}],
    ids=["lone-surrogate", "nan-vector"],
)
def test_update_rejected_by_lancedb_preserves_existing_record(
    tmp_path: Path, invalid: dict[str, object]
) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    original = MemoryRecord(content="original content", embedding=[1.0, 0.0])
    storage.save([original])

    with pytest.raises((ValueError, RuntimeError)):
        storage.update(original.model_copy(update=invalid))

    assert storage.get_record(original.id) == original
    assert storage.count() == 1


@pytest.mark.parametrize("copies", [2, 4])
def test_update_collapses_rows_that_share_an_id(tmp_path: Path, copies: int) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    original = MemoryRecord(
        id="user's memory", content="original content", embedding=[1.0, 0.0]
    )
    other = MemoryRecord(content="other content", embedding=[0.9, 0.1])
    for _ in range(copies):
        storage.save([original])
    storage.save([other])

    replacement = original.model_copy(update={"content": "replacement content"})
    storage.update(replacement)

    assert storage.count() == 2
    assert storage.get_record(original.id) == replacement
    hits = [record.id for record, _ in storage.search([1.0, 0.0], limit=3)]
    assert hits == [original.id, other.id]


def test_update_with_unknown_id_inserts_the_record(tmp_path: Path) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    record = MemoryRecord(content="new content", embedding=[1.0, 0.0])

    storage.update(record)

    assert storage.get_record(record.id) == record
    assert storage.count() == 1
