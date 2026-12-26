"""Run the upstream storage contracts unchanged against live Aerospike."""

from datetime import datetime

import crewai.memory.storage.aerospike_storage as aerospike_storage
from crewai.memory.storage.aerospike_storage import AerospikeStorage
from crewai.memory.types import MemoryRecord
import pytest

from tests.memory.test_storage_backend_async_parity import (
    TestStorageErrors as TestStorageErrors,
)
from tests.memory.test_storage_backend_contract import (
    TestCount as TestCount,
    TestEmptyStore as TestEmptyStore,
    TestListRecords as TestListRecords,
    TestSaveAndGet as TestSaveAndGet,
    TestUpdate as TestUpdate,
)


@pytest.mark.parametrize(
    "invalid_value",
    [datetime(2026, 1, 1), {"tag"}],
    ids=["datetime", "set"],
)
def test_update_serialization_failure_preserves_existing_record(
    storage: AerospikeStorage, invalid_value: object
) -> None:
    original = MemoryRecord(
        content="original",
        scope="/notes",
        metadata={"version": 1},
        embedding=[1.0, 0.0],
    )
    storage.save([original])
    replacement = original.model_copy(
        update={
            "content": "replacement",
            "scope": "/moved",
            "metadata": {"value": invalid_value},
        }
    )

    with pytest.raises(TypeError, match="not JSON serializable"):
        storage.update(replacement)

    assert storage.get_record(original.id) == original
    assert storage.count() == 1


def test_scope_count_is_exact_beyond_the_entry_scan_limit(
    storage: AerospikeStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [
        MemoryRecord(content=f"memory {i}", scope=scope)
        for scope in ("/a", "/a/b", "/other")
        for i in range(3)
    ]
    storage.save(records)
    monkeypatch.setattr(aerospike_storage, "_SCAN_ENTRIES_LIMIT", 2)

    assert storage.count() == storage.get_scope_info("/").record_count == 9
    assert storage.count("/a") == storage.get_scope_info("/a").record_count == 6
