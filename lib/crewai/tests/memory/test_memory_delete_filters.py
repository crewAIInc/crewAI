"""Regression tests for scoped and combined filters in memory storage delete()."""

from __future__ import annotations

from datetime import datetime, timedelta
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

from crewai.memory.memory_scope import MemoryScope
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory
import pytest


DIM = 4
BASE_TIME = datetime(2026, 6, 1, 12, 0, 0)


def _record(
    record_id: str,
    scope: str,
    *,
    categories: list[str] | None = None,
    metadata: dict[str, object] | None = None,
    created_at: datetime = BASE_TIME,
) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        content=f"content for {record_id}",
        scope=scope,
        categories=categories if categories is not None else ["general"],
        metadata=metadata if metadata is not None else {},
        embedding=[0.25, 0.25, 0.25, 0.25],
        created_at=created_at,
        last_accessed=created_at,
    )


def _lancedb_ids(storage: LanceDBStorage) -> set[str]:
    return {record.id for record in storage.list_records(limit=100)}


def test_lancedb_delete_scope_preserves_root_records(tmp_path: Path) -> None:
    storage = LanceDBStorage(path=tmp_path / "lancedb", vector_dim=DIM, compact_every=0)
    storage.save(
        [
            _record("root-note", "/"),
            _record("sales-q1", "/team/sales"),
            _record("sales-deal", "/team/sales/deals"),
            _record("eng-note", "/team/engineering"),
        ]
    )

    deleted = storage.delete(scope_prefix="/team/sales")

    assert deleted == 2
    assert _lancedb_ids(storage) == {"root-note", "eng-note"}


def test_lancedb_delete_scope_and_older_than_respects_cutoff(tmp_path: Path) -> None:
    cutoff = BASE_TIME
    old_time = BASE_TIME - timedelta(days=5)
    new_time = BASE_TIME + timedelta(days=1)

    storage = LanceDBStorage(path=tmp_path / "lancedb", vector_dim=DIM, compact_every=0)
    storage.save(
        [
            _record("root-old", "/", created_at=old_time),
            _record("root-new", "/", created_at=new_time),
            _record("sales-old", "/team/sales", created_at=old_time),
            _record("sales-new", "/team/sales", created_at=new_time),
            _record("eng-old", "/team/engineering", created_at=old_time),
        ]
    )

    deleted = storage.delete(scope_prefix="/team/sales", older_than=cutoff)

    assert deleted == 1
    assert _lancedb_ids(storage) == {
        "root-old",
        "root-new",
        "sales-new",
        "eng-old",
    }


def test_lancedb_delete_record_ids_respects_scope_and_older_than(
    tmp_path: Path,
) -> None:
    cutoff = BASE_TIME
    old_time = BASE_TIME - timedelta(days=3)
    new_time = BASE_TIME + timedelta(days=2)

    storage = LanceDBStorage(path=tmp_path / "lancedb", vector_dim=DIM, compact_every=0)
    storage.save(
        [
            _record("acme-old", "/tenant/acme", created_at=old_time),
            _record("acme-new", "/tenant/acme", created_at=new_time),
            _record("acme-new-2", "/tenant/acme", created_at=new_time),
            _record("globex-old", "/tenant/globex", created_at=old_time),
        ]
    )

    deleted_scoped = storage.delete(
        scope_prefix="/tenant/acme",
        record_ids=["globex-old", "acme-new"],
    )
    assert deleted_scoped == 1
    assert _lancedb_ids(storage) == {"acme-old", "acme-new-2", "globex-old"}

    deleted_cutoff = storage.delete(
        scope_prefix="/tenant/acme",
        record_ids=["acme-old", "acme-new-2"],
        older_than=cutoff,
    )
    assert deleted_cutoff == 1
    assert _lancedb_ids(storage) == {"acme-new-2", "globex-old"}


def test_lancedb_delete_record_ids_with_categories_or_metadata_respects_record_ids(
    tmp_path: Path,
) -> None:
    storage = LanceDBStorage(path=tmp_path / "lancedb", vector_dim=DIM, compact_every=0)
    storage.save(
        [
            _record(
                "invoice-1",
                "/billing",
                categories=["billing"],
                metadata={"region": "eu"},
            ),
            _record(
                "invoice-2",
                "/billing",
                categories=["billing"],
                metadata={"region": "eu"},
            ),
        ]
    )

    deleted_by_cat = storage.delete(
        record_ids=["invoice-1"],
        categories=["billing"],
    )
    assert deleted_by_cat == 1
    assert _lancedb_ids(storage) == {"invoice-2"}

    deleted_by_meta = storage.delete(
        record_ids=["nonexistent-id"],
        metadata_filter={"region": "eu"},
    )
    assert deleted_by_meta == 0
    assert _lancedb_ids(storage) == {"invoice-2"}


def test_memory_scope_forget_record_ids_cannot_cross_tenant_boundary(
    tmp_path: Path,
) -> None:
    embedder = MagicMock(side_effect=lambda texts: [[0.25] * DIM for _ in texts])
    storage = LanceDBStorage(path=tmp_path / "lancedb", vector_dim=DIM, compact_every=0)
    memory = Memory(storage=storage, llm=MagicMock(), embedder=embedder)

    acme_rec = memory.remember("Acme contract", scope="/tenant/acme")
    globex_rec = memory.remember("Globex contract", scope="/tenant/globex")
    assert acme_rec is not None and globex_rec is not None

    acme_scope = MemoryScope(memory=memory, root_path="/tenant/acme")

    assert acme_scope.forget(record_ids=[globex_rec.id]) == 0
    assert _lancedb_ids(storage) == {acme_rec.id, globex_rec.id}

    assert acme_scope.forget(record_ids=[acme_rec.id]) == 1
    assert _lancedb_ids(storage) == {globex_rec.id}


@pytest.mark.skipif(
    importlib.util.find_spec("qdrant_edge") is None,
    reason="qdrant-edge-py not installed",
)
def test_qdrant_edge_delete_record_ids_respects_scope_prefix(tmp_path: Path) -> None:
    from crewai.memory.storage.qdrant_edge_storage import QdrantEdgeStorage

    storage = QdrantEdgeStorage(path=tmp_path / "qdrant", vector_dim=DIM)
    try:
        storage.save(
            [
                _record("acme-1", "/tenant/acme"),
                _record("globex-1", "/tenant/globex"),
            ]
        )

        deleted = storage.delete(
            scope_prefix="/tenant/acme",
            record_ids=["globex-1", "acme-1"],
        )

        assert deleted == 1
        assert {record.id for record in storage.list_records()} == {"globex-1"}
    finally:
        storage.close()
