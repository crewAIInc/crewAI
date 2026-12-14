"""Tests for the offline Memory evaluation recipe (crewai.memory.eval)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from crewai.memory.eval import (
    EvalReport,
    MemoryEvalCorpus,
    MemoryEvalQuery,
    MemoryEvalRecord,
    QueryResult,
    _InMemoryStorage,
    _fake_embed,
    run_eval,
)
from crewai.memory.types import MemoryRecord


# ---------------------------------------------------------------------------
# _fake_embed
# ---------------------------------------------------------------------------


def test_fake_embed_is_deterministic():
    a = _fake_embed(["hello world"])
    b = _fake_embed(["hello world"])
    assert a == b


def test_fake_embed_distinct_texts_differ():
    a = _fake_embed(["apple"])[0]
    b = _fake_embed(["orange"])[0]
    assert a != b


def test_fake_embed_returns_unit_vectors():
    import math
    for text in ["foo", "bar baz", "crewai memory"]:
        vec = _fake_embed([text])[0]
        magnitude = math.sqrt(sum(x * x for x in vec))
        assert abs(magnitude - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# _InMemoryStorage
# ---------------------------------------------------------------------------


def _make_record(rid: str, content: str, scope: str = "/", importance: float = 0.5) -> MemoryRecord:
    emb = _fake_embed([content])[0]
    return MemoryRecord(
        id=rid,
        content=content,
        scope=scope,
        importance=importance,
        embedding=emb,
        created_at=datetime(2024, 1, 1),
        last_accessed=datetime(2024, 1, 1),
    )


def test_in_memory_storage_save_and_retrieve():
    storage = _InMemoryStorage()
    r = _make_record("r1", "Paris is the capital of France")
    storage.save([r])
    assert storage.get_record("r1") is not None
    assert storage.count() == 1


def test_in_memory_storage_search_returns_closest():
    storage = _InMemoryStorage()
    r1 = _make_record("r1", "machine learning algorithms")
    r2 = _make_record("r2", "Italian Renaissance painting")
    storage.save([r1, r2])

    query_emb = _fake_embed(["machine learning algorithms"])[0]
    results = storage.search(query_emb, limit=1)
    assert len(results) == 1
    assert results[0][0].id == "r1"


def test_in_memory_storage_scope_filter():
    storage = _InMemoryStorage()
    r1 = _make_record("r1", "topic A", scope="/science")
    r2 = _make_record("r2", "topic B", scope="/arts")
    storage.save([r1, r2])

    query_emb = _fake_embed(["topic"])[0]
    results = storage.search(query_emb, scope_prefix="/science")
    assert all(r.scope.startswith("/science") for r, _ in results)
    assert len(results) == 1


def test_in_memory_storage_reset():
    storage = _InMemoryStorage()
    storage.save([_make_record("r1", "hello"), _make_record("r2", "world")])
    storage.reset()
    assert storage.count() == 0


def test_in_memory_storage_touch_records_is_noop():
    """touch_records must not update timestamps in eval mode."""
    storage = _InMemoryStorage()
    r = _make_record("r1", "content")
    storage.save([r])
    original_accessed = storage.get_record("r1").last_accessed
    storage.touch_records(["r1"])
    assert storage.get_record("r1").last_accessed == original_accessed


# ---------------------------------------------------------------------------
# run_eval: recall@k
# ---------------------------------------------------------------------------


def _make_corpus(fixed_now: datetime | None = None) -> MemoryEvalCorpus:
    now = fixed_now or datetime(2024, 6, 1)
    records = [
        MemoryEvalRecord(
            id="r1",
            content="Python is a high-level programming language",
            scope="/tech",
            categories=["programming"],
            importance=0.8,
            created_at=now - timedelta(days=5),
        ),
        MemoryEvalRecord(
            id="r2",
            content="The Eiffel Tower is located in Paris",
            scope="/travel",
            categories=["geography"],
            importance=0.5,
            created_at=now - timedelta(days=10),
        ),
        MemoryEvalRecord(
            id="r3",
            content="Photosynthesis converts sunlight into energy",
            scope="/science",
            categories=["biology"],
            importance=0.6,
            created_at=now - timedelta(days=1),
        ),
    ]
    queries = [
        MemoryEvalQuery(
            query="Python programming language",
            expected_ids=["r1"],
            scope=None,
        ),
        MemoryEvalQuery(
            query="Paris landmarks",
            expected_ids=["r2"],
            scope=None,
        ),
    ]
    return MemoryEvalCorpus(records=records, queries=queries, fixed_now=now)


def test_run_eval_returns_one_report_per_candidate():
    corpus = _make_corpus()
    candidates = [
        {"semantic_weight": 0.5, "recency_weight": 0.3, "importance_weight": 0.2},
        {"semantic_weight": 0.7, "recency_weight": 0.2, "importance_weight": 0.1},
    ]
    reports = run_eval(corpus, candidates, k=3)
    assert len(reports) == 2


def test_run_eval_report_has_correct_query_count():
    corpus = _make_corpus()
    reports = run_eval(corpus, [{"semantic_weight": 0.5}], k=3)
    assert len(reports[0].query_results) == len(corpus.queries)


def test_run_eval_recall_at_k_in_range():
    corpus = _make_corpus()
    reports = run_eval(corpus, [{}], k=3)
    for qr in reports[0].query_results:
        assert 0.0 <= qr.recall_at_k <= 1.0


def test_run_eval_perfect_recall_for_exact_query():
    """An exact-content query must retrieve its record (recall@k == 1.0)."""
    now = datetime(2024, 6, 1)
    records = [
        MemoryEvalRecord(
            id="exact",
            content="uniquely identifiable content string xyz123",
            scope="/test",
            importance=0.5,
            created_at=now,
        ),
    ]
    queries = [
        MemoryEvalQuery(
            query="uniquely identifiable content string xyz123",
            expected_ids=["exact"],
        )
    ]
    corpus = MemoryEvalCorpus(records=records, queries=queries, fixed_now=now)
    reports = run_eval(corpus, [{"semantic_weight": 0.9}], k=1)
    assert reports[0].query_results[0].recall_at_k == 1.0


# ---------------------------------------------------------------------------
# run_eval: scope violations
# ---------------------------------------------------------------------------


def test_run_eval_scope_violations_detected():
    now = datetime(2024, 6, 1)
    records = [
        MemoryEvalRecord(id="r1", content="topic", scope="/allowed", importance=0.5, created_at=now),
        MemoryEvalRecord(id="r2", content="topic", scope="/forbidden", importance=0.9, created_at=now),
    ]
    queries = [
        MemoryEvalQuery(
            query="topic",
            expected_ids=["r1"],
            allowed_scopes=["/allowed"],
        )
    ]
    corpus = MemoryEvalCorpus(records=records, queries=queries, fixed_now=now)
    # High importance_weight so r2 ranks first despite being in /forbidden
    reports = run_eval(corpus, [{"importance_weight": 0.9, "semantic_weight": 0.1, "recency_weight": 0.0}], k=2)
    assert reports[0].total_scope_violations >= 1


def test_run_eval_no_scope_violations_when_no_constraint():
    corpus = _make_corpus()
    reports = run_eval(corpus, [{}], k=3)
    # allowed_scopes is None on all queries -> no violation counting
    assert reports[0].total_scope_violations == 0


# ---------------------------------------------------------------------------
# run_eval: fixed clock / recency determinism
# ---------------------------------------------------------------------------


def test_run_eval_fixed_clock_gives_deterministic_results():
    corpus = _make_corpus(fixed_now=datetime(2024, 6, 1))
    r1 = run_eval(corpus, [{"recency_weight": 0.5}], k=3)
    r2 = run_eval(corpus, [{"recency_weight": 0.5}], k=3)
    for qr1, qr2 in zip(r1[0].query_results, r2[0].query_results, strict=False):
        assert qr1.retrieved_ids == qr2.retrieved_ids


def test_run_eval_recency_weight_affects_ranking():
    """Higher recency_weight should favour newer records."""
    now = datetime(2024, 6, 1)
    records = [
        MemoryEvalRecord(
            id="old",
            content="common topic",
            scope="/",
            importance=0.5,
            created_at=now - timedelta(days=200),
        ),
        MemoryEvalRecord(
            id="new",
            content="common topic",
            scope="/",
            importance=0.5,
            created_at=now - timedelta(days=1),
        ),
    ]
    queries = [MemoryEvalQuery(query="common topic", expected_ids=["new"])]
    corpus = MemoryEvalCorpus(records=records, queries=queries, fixed_now=now)

    # With high recency_weight the newer record should be ranked first
    reports = run_eval(corpus, [{"recency_weight": 0.8, "semantic_weight": 0.1, "importance_weight": 0.1}], k=1)
    assert reports[0].query_results[0].retrieved_ids[0] == "new"


# ---------------------------------------------------------------------------
# run_eval: latency reported
# ---------------------------------------------------------------------------


def test_run_eval_latency_is_non_negative():
    corpus = _make_corpus()
    reports = run_eval(corpus, [{}], k=3)
    for qr in reports[0].query_results:
        assert qr.latency_ms >= 0.0


# ---------------------------------------------------------------------------
# EvalReport __str__
# ---------------------------------------------------------------------------


def test_eval_report_str_contains_key_fields():
    corpus = _make_corpus()
    reports = run_eval(corpus, [{"semantic_weight": 0.6}], k=3)
    text = str(reports[0])
    assert "recall@k" in text
    assert "scope violations" in text
    assert "latency" in text


# ---------------------------------------------------------------------------
# run_eval: does NOT modify production memory (read_only guarantee)
# ---------------------------------------------------------------------------


def test_run_eval_does_not_call_remember(monkeypatch):
    """run_eval must never call Memory.remember() or modify any external store."""
    from crewai.memory import unified_memory as um

    remember_called = []

    original = um.Memory.remember if hasattr(um, "Memory") else None

    def patched_remember(self, *args, **kwargs):
        remember_called.append(True)
        if original:
            return original(self, *args, **kwargs)

    monkeypatch.setattr(um.Memory, "remember", patched_remember, raising=False)

    corpus = _make_corpus()
    run_eval(corpus, [{}], k=3)
    assert not remember_called, "run_eval must not call Memory.remember()"
