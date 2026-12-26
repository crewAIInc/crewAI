"""Deep recall must search the requested scope itself and stay inside it.

``RecallFlow.filter_and_chunk`` used ``storage.list_scopes(scope)`` as the
candidate set, but that returns only immediate child scopes, so records
stored exactly at the requested scope (including root ``/``) were missed by
deep recall whenever a child scope existed. LLM-suggested scopes were also
searched verbatim, letting a suggestion escape a ``root_scope`` restriction.
These tests run against a real temporary LanceDB table.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from crewai.memory.analyze import QueryAnalysis
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory


DIM = 4


def _record(record_id: str, scope: str) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        content=f"content of {record_id}",
        scope=scope,
        embedding=[0.1] * DIM,
    )


def _memory(
    tmp_path: Path,
    records: list[MemoryRecord],
    root_scope: str | None = None,
    llm: MagicMock | None = None,
) -> Memory:
    storage = LanceDBStorage(path=tmp_path / "mem", vector_dim=DIM, compact_every=0)
    storage.save(records)
    embedder = MagicMock(side_effect=lambda texts: [[0.1] * DIM for _ in texts])
    return Memory(
        storage=storage,
        root_scope=root_scope,
        llm=llm or MagicMock(),
        embedder=embedder,
    )


def test_deep_recall_includes_records_at_exact_scope(tmp_path: Path) -> None:
    memory = _memory(
        tmp_path,
        [
            _record("exact", "/crew/research"),
            _record("child", "/crew/research/market"),
            _record("root", "/"),
        ],
    )

    scoped = {m.record.id for m in memory.recall("q", scope="/crew/research")}
    assert scoped == {"exact", "child"}

    at_root = {m.record.id for m in memory.recall("q")}
    assert at_root == {"exact", "child", "root"}


def test_deep_recall_suggested_scopes_stay_inside_root_scope(
    tmp_path: Path,
) -> None:
    llm = MagicMock()
    llm.supports_function_calling.return_value = True
    llm.call.return_value = QueryAnalysis(
        keywords=[],
        suggested_scopes=["/tenant-b"],
        complexity="simple",
        recall_queries=["secret plans"],
    )
    memory = _memory(
        tmp_path,
        [
            _record("a1", "/tenant-a/notes"),
            _record("b1", "/tenant-b/secrets"),
        ],
        root_scope="/tenant-a",
        llm=llm,
    )

    # Long query (>250 chars) so LLM query analysis runs and its suggested
    # scopes are used; the suggestion is outside /tenant-a.
    long_query = "please recall everything relevant " * 20
    matches = {m.record.id for m in memory.recall(long_query)}
    assert matches == {"a1"}
