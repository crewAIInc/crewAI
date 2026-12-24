"""Timezone-aware timestamps entering the memory system."""

from datetime import datetime, timedelta, timezone

from crewai.memory.recall_flow import RecallState
from crewai.memory.types import (
    MemoryConfig,
    MemoryRecord,
    compute_composite_score,
)


def test_aware_created_at_is_normalized_and_scored() -> None:
    created = datetime.now(timezone.utc) - timedelta(days=1)
    record = MemoryRecord(content="x", created_at=created)

    assert record.created_at.tzinfo is None
    assert record.created_at == created.replace(tzinfo=None)

    score, reasons = compute_composite_score(record, 0.9, MemoryConfig())
    assert 0.0 < score <= 1.0
    assert "semantic" in reasons


def test_non_utc_offset_is_converted_not_dropped() -> None:
    # 2026-12-23 08:00 at +08:00 is 2026-12-23 00:00 UTC.
    record = MemoryRecord.model_validate_json(
        '{"content": "y", "created_at": "2026-12-23T08:00:00+08:00",'
        ' "last_accessed": "2026-12-23T00:00:00Z"}'
    )

    assert record.created_at == datetime(2026, 12, 23, 0, 0)
    assert record.last_accessed == datetime(2026, 12, 23, 0, 0)


def test_naive_timestamps_pass_through() -> None:
    record = MemoryRecord(content="z", created_at=datetime(2026, 1, 2, 3, 4, 5))

    assert record.created_at == datetime(2026, 1, 2, 3, 4, 5)


def test_aware_time_cutoff_is_normalized() -> None:
    state = RecallState(
        query="q",
        time_cutoff=datetime(2026, 12, 23, 8, 0, tzinfo=timezone(timedelta(hours=8))),
    )

    assert state.time_cutoff == datetime(2026, 12, 23, 0, 0)
