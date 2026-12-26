"""Regression tests for storage-listing failures in EncodingFlow.parallel_analyze.

The scope/category listings only feed LLM *suggestion* lists. The sibling step
``parallel_find_similar`` already treats storage failures as "treat item as
new"; ``parallel_analyze`` must likewise degrade gracefully instead of crashing
the whole save pipeline.
"""

from pathlib import Path
from unittest.mock import MagicMock

from crewai.memory.encoding_flow import EncodingFlow, ItemState
from crewai.memory.types import MemoryConfig


def _flow(storage: MagicMock) -> EncodingFlow:
    return EncodingFlow(
        storage=storage,
        llm=MagicMock(),
        embedder=lambda texts: [[0.1] * 4 for _ in texts],
        config=MemoryConfig(),
    )


def _item_needing_fields() -> ItemState:
    return ItemState(
        content="user prefers dark mode",
        scope=None,
        categories=None,
        importance=None,
        embedding=[0.1, 0.2, 0.3, 0.4],
    )


def test_scope_listing_failure_still_analyzes(tmp_path: Path) -> None:
    storage = MagicMock()
    storage.list_scopes.side_effect = RuntimeError("transient storage read failure")
    storage.list_categories.return_value = {}
    flow = _flow(storage)
    item = _item_needing_fields()
    flow.state.items = [item]

    flow.parallel_analyze()

    assert item.plan is not None and item.plan.insert_new
    storage.list_categories.assert_called_once()


def test_category_listing_failure_still_analyzes(tmp_path: Path) -> None:
    storage = MagicMock()
    storage.list_scopes.return_value = ["/projects"]
    storage.list_categories.side_effect = RuntimeError("transient storage read failure")
    flow = _flow(storage)
    item = _item_needing_fields()
    flow.state.items = [item]

    flow.parallel_analyze()

    assert item.plan is not None and item.plan.insert_new


def test_both_listing_failures_still_analyze(tmp_path: Path) -> None:
    storage = MagicMock()
    storage.list_scopes.side_effect = RuntimeError("transient storage read failure")
    storage.list_categories.side_effect = RuntimeError("transient storage read failure")
    flow = _flow(storage)
    item = _item_needing_fields()
    flow.state.items = [item]

    flow.parallel_analyze()

    assert item.plan is not None and item.plan.insert_new
    assert item.resolved_scope  # defaults applied, item still persisted-able


def test_kickoff_survives_listing_failure(tmp_path: Path) -> None:
    """End-to-end: the whole save pipeline completes despite the listing failure."""
    storage = MagicMock()
    storage.search.return_value = []
    storage.list_scopes.side_effect = RuntimeError("transient storage read failure")
    storage.list_categories.side_effect = RuntimeError("transient storage read failure")
    flow = _flow(storage)

    flow.kickoff(inputs={"items": [{"content": "user prefers dark mode"}]})

    assert flow.state.items[0].result_record is not None
    storage.save.assert_called_once()


def test_consolidation_update_preserves_private_and_source() -> None:
    from crewai.memory.analyze import ConsolidationAction, ConsolidationPlan
    from crewai.memory.types import MemoryRecord

    existing = MemoryRecord(
        id="rec-1",
        content="alice secret v1",
        scope="/s",
        categories=["c"],
        importance=0.9,
        embedding=[1.0, 0.0],
        source="alice",
        private=True,
    )

    class Storage:
        def __init__(self) -> None:
            self.records = {existing.id: existing}

        def search(self, emb, scope_prefix=None, categories=None, limit=5, min_score=0.0):
            return [(existing, 0.99)]

        def delete(self, record_ids=None, **kw):
            for rid in record_ids or []:
                self.records.pop(rid, None)
            return len(record_ids or [])

        def update(self, record) -> None:
            self.records[record.id] = record

        def save(self, records) -> None:
            for r in records:
                self.records[r.id] = r

    class LLM:
        def supports_function_calling(self) -> bool:
            return False

        def call(self, messages, **kw):
            return ConsolidationPlan(
                actions=[
                    ConsolidationAction(
                        action="update",
                        record_id="rec-1",
                        new_content="alice secret v2",
                    )
                ],
                insert_new=False,
            )

    storage = Storage()
    flow = EncodingFlow(
        storage=storage,
        llm=LLM(),
        embedder=lambda texts: [[1.0, 0.0] for _ in texts],
    )
    flow.kickoff(
        inputs={
            "items": [
                {
                    "content": "alice secret v2",
                    "scope": "/s",
                    "categories": ["c"],
                    "metadata": {},
                    "importance": 0.9,
                    "source": "alice",
                    "private": True,
                    "root_scope": None,
                }
            ]
        }
    )

    rec = storage.records["rec-1"]
    assert rec.content == "alice secret v2"
    assert rec.private is True
    assert rec.source == "alice"
