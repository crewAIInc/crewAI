"""Offline evaluation recipe for Memory weight/threshold tuning.

Usage
-----
Run a grid of candidate configurations against a frozen synthetic corpus
without touching any production memory store::

    from crewai.memory.eval import MemoryEvalCorpus, MemoryEvalQuery, run_eval

    corpus = MemoryEvalCorpus(
        records=[...],       # MemoryEvalRecord entries
        queries=[...],       # MemoryEvalQuery entries
        fixed_now=datetime(2024, 6, 1),
    )

    report = run_eval(
        corpus=corpus,
        candidates=[
            {"semantic_weight": 0.6, "recency_weight": 0.2, "importance_weight": 0.2},
            {"semantic_weight": 0.5, "recency_weight": 0.3, "importance_weight": 0.2},
        ],
        k=5,
    )
    for r in report:
        print(r)

Design constraints
------------------
- read_only=True on every Memory instance: access timestamps are never updated.
- A fixed clock is injected via ``fixed_now`` so recency scores are deterministic
  regardless of when the evaluation runs.
- Embeddings are deterministic fake vectors derived from token hashes; no API
  calls are made.
- The LLM is never called (depth="shallow" recall only).
- No production memory store is modified; an in-process dict-backed storage is
  used for each evaluation run.
- Candidate configurations are emitted for human review; nothing is applied
  automatically.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from crewai.memory.types import (
    MemoryConfig,
    MemoryRecord,
    ScopeInfo,
    compute_composite_score,
    embed_text,
)


# ---------------------------------------------------------------------------
# Deterministic fake embedder
# ---------------------------------------------------------------------------

_EMBED_DIM = 32  # small dimension keeps tests fast


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Produce deterministic unit vectors from text hashes.

    Two identical strings produce identical vectors; different strings produce
    different (but reproducible) vectors. No external API is called.
    """
    result: list[list[float]] = []
    for text in texts:
        digest = hashlib.sha256(text.encode()).digest()
        raw = [
            int.from_bytes(digest[i : i + 2], "big") / 65535.0
            for i in range(0, _EMBED_DIM * 2, 2)
        ]
        magnitude = math.sqrt(sum(x * x for x in raw)) or 1.0
        result.append([x / magnitude for x in raw])
    return result


# ---------------------------------------------------------------------------
# In-process storage backend (no disk, no LanceDB, no Qdrant)
# ---------------------------------------------------------------------------


class _InMemoryStorage:
    """Dict-backed StorageBackend for evaluation -- zero external dependencies."""

    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}

    def save(self, records: list[MemoryRecord]) -> None:
        for r in records:
            self._records[r.id] = r

    async def asave(self, records: list[MemoryRecord]) -> None:
        self.save(records)

    def _cosine(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(x * x for x in b)) or 1.0
        return dot / (na * nb)

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        results = []
        for r in self._records.values():
            if scope_prefix and not r.scope.startswith(scope_prefix):
                continue
            if categories and not any(c in r.categories for c in categories):
                continue
            if r.embedding:
                score = self._cosine(query_embedding, r.embedding)
            else:
                score = 0.0
            if score >= min_score:
                results.append((r, score))
        results.sort(key=lambda t: t[1], reverse=True)
        return results[:limit]

    async def asearch(self, *args: Any, **kwargs: Any) -> list[tuple[MemoryRecord, float]]:
        return self.search(*args, **kwargs)

    def delete(self, **kwargs: Any) -> int:
        return 0

    async def adelete(self, **kwargs: Any) -> int:
        return 0

    def update(self, record: MemoryRecord) -> None:
        self._records[record.id] = record

    def get_record(self, record_id: str) -> MemoryRecord | None:
        return self._records.get(record_id)

    def list_records(
        self,
        scope_prefix: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        recs = list(self._records.values())
        if scope_prefix:
            recs = [r for r in recs if r.scope.startswith(scope_prefix)]
        recs.sort(key=lambda r: r.created_at, reverse=True)
        return recs[offset : offset + limit]

    def get_scope_info(self, scope: str) -> ScopeInfo:
        recs = [r for r in self._records.values() if r.scope.startswith(scope)]
        return ScopeInfo(
            path=scope,
            record_count=len(recs),
            categories=list({c for r in recs for c in r.categories}),
            oldest_record=min((r.created_at for r in recs), default=None),
            newest_record=max((r.created_at for r in recs), default=None),
            child_scopes=[],
        )

    def list_scopes(self, parent: str = "/") -> list[str]:
        scopes: set[str] = set()
        for r in self._records.values():
            if r.scope.startswith(parent):
                tail = r.scope[len(parent):]
                child = tail.split("/")[0]
                if child:
                    scopes.add(f"{parent.rstrip('/')}/{child}")
        return sorted(scopes)

    def list_categories(self, scope_prefix: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self._records.values():
            if scope_prefix and not r.scope.startswith(scope_prefix):
                continue
            for c in r.categories:
                counts[c] = counts.get(c, 0) + 1
        return counts

    def count(self, scope_prefix: str | None = None) -> int:
        if scope_prefix is None:
            return len(self._records)
        return sum(1 for r in self._records.values() if r.scope.startswith(scope_prefix))

    def reset(self, scope_prefix: str | None = None) -> None:
        if scope_prefix is None:
            self._records.clear()
        else:
            for rid in [rid for rid, r in self._records.items() if r.scope.startswith(scope_prefix)]:
                del self._records[rid]

    def touch_records(self, record_ids: list[str]) -> None:
        pass  # read_only evaluation: never update access timestamps


# ---------------------------------------------------------------------------
# Corpus schema
# ---------------------------------------------------------------------------


class MemoryEvalRecord(BaseModel):
    """A single record in the synthetic evaluation corpus."""

    id: str
    content: str
    scope: str = "/"
    categories: list[str] = []
    importance: float = 0.5
    created_at: datetime
    metadata: dict[str, Any] = {}


class MemoryEvalQuery(BaseModel):
    """A single evaluation query with its expected result IDs and allowed scopes."""

    query: str
    expected_ids: list[str]
    scope: str | None = None
    categories: list[str] | None = None
    allowed_scopes: list[str] | None = None  # None = no scope constraint checked


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    """Per-query metrics for one candidate configuration."""

    query: str
    recall_at_k: float
    scope_violations: int
    latency_ms: float
    retrieved_ids: list[str]
    expected_ids: list[str]


@dataclass
class EvalReport:
    """Evaluation report for one candidate configuration."""

    candidate: dict[str, Any]
    query_results: list[QueryResult] = field(default_factory=list)

    @property
    def mean_recall_at_k(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.recall_at_k for r in self.query_results) / len(self.query_results)

    @property
    def total_scope_violations(self) -> int:
        return sum(r.scope_violations for r in self.query_results)

    @property
    def mean_latency_ms(self) -> float:
        if not self.query_results:
            return 0.0
        return sum(r.latency_ms for r in self.query_results) / len(self.query_results)

    def __str__(self) -> str:
        lines = [
            f"Candidate: {self.candidate}",
            f"  mean recall@k : {self.mean_recall_at_k:.3f}",
            f"  scope violations: {self.total_scope_violations}",
            f"  mean latency (ms): {self.mean_latency_ms:.1f}",
        ]
        for qr in self.query_results:
            hit = "✓" if qr.recall_at_k == 1.0 else "✗"
            lines.append(
                f"  {hit} [{qr.recall_at_k:.2f}] {qr.query!r}"
                f" violations={qr.scope_violations}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Corpus container
# ---------------------------------------------------------------------------


@dataclass
class MemoryEvalCorpus:
    """Frozen synthetic memory corpus for offline evaluation.

    Args:
        records: The synthetic memory records to populate the store with.
        queries: The evaluation queries with expected results.
        fixed_now: Fixed wall-clock time injected into recency scoring so that
            decay values are deterministic across runs.
    """

    records: list[MemoryEvalRecord]
    queries: list[MemoryEvalQuery]
    fixed_now: datetime = field(default_factory=lambda: datetime(2024, 6, 1))


# ---------------------------------------------------------------------------
# Core evaluation runner
# ---------------------------------------------------------------------------


def _build_storage(corpus: MemoryEvalCorpus) -> _InMemoryStorage:
    """Populate an in-process store with the corpus records and their embeddings."""
    storage = _InMemoryStorage()
    contents = [r.content for r in corpus.records]
    embeddings = _fake_embed(contents)
    records = []
    for eval_rec, emb in zip(corpus.records, embeddings, strict=False):
        records.append(
            MemoryRecord(
                id=eval_rec.id,
                content=eval_rec.content,
                scope=eval_rec.scope,
                categories=eval_rec.categories,
                importance=eval_rec.importance,
                created_at=eval_rec.created_at,
                last_accessed=eval_rec.created_at,
                embedding=emb,
                metadata=eval_rec.metadata,
            )
        )
    storage.save(records)
    return storage


def _recall_shallow(
    query: str,
    storage: _InMemoryStorage,
    config: MemoryConfig,
    scope: str | None,
    categories: list[str] | None,
    k: int,
    fixed_now: datetime,
) -> tuple[list[str], float]:
    """Run a shallow (no-LLM) recall and return (retrieved_ids, latency_ms).

    Uses ``fixed_now`` to override ``datetime.utcnow()`` in the composite scorer
    so recency decay is deterministic.
    """
    t0 = time.perf_counter()
    query_emb = _fake_embed([query])[0]
    raw = storage.search(
        query_emb,
        scope_prefix=scope,
        categories=categories,
        limit=k * config.recall_oversample_factor,
        min_score=0.0,
    )

    # Score with fixed clock by temporarily substituting created_at ages
    scored: list[tuple[MemoryRecord, float]] = []
    for rec, sem_score in raw:
        # Patch created_at via a temporary copy so fixed_now is respected
        age_seconds = (fixed_now - rec.created_at).total_seconds()
        age_days = max(age_seconds / 86400.0, 0.0)
        decay = 0.5 ** (age_days / config.recency_half_life_days)
        composite = (
            config.semantic_weight * sem_score
            + config.recency_weight * decay
            + config.importance_weight * rec.importance
        )
        scored.append((rec, composite))

    scored.sort(key=lambda t: t[1], reverse=True)
    retrieved_ids = [r.id for r, _ in scored[:k]]
    latency_ms = (time.perf_counter() - t0) * 1000
    return retrieved_ids, latency_ms


def _eval_query(
    eq: MemoryEvalQuery,
    storage: _InMemoryStorage,
    config: MemoryConfig,
    k: int,
    fixed_now: datetime,
) -> QueryResult:
    retrieved_ids, latency_ms = _recall_shallow(
        query=eq.query,
        storage=storage,
        config=config,
        scope=eq.scope,
        categories=eq.categories,
        k=k,
        fixed_now=fixed_now,
    )

    # recall@k: fraction of expected IDs found in the top-k results
    expected_set = set(eq.expected_ids)
    hits = sum(1 for rid in retrieved_ids if rid in expected_set)
    recall_at_k = hits / len(expected_set) if expected_set else 1.0

    # scope violations: retrieved records outside the allowed scopes
    violations = 0
    if eq.allowed_scopes is not None:
        for rid in retrieved_ids:
            rec = storage.get_record(rid)
            if rec is not None:
                if not any(rec.scope.startswith(s) for s in eq.allowed_scopes):
                    violations += 1

    return QueryResult(
        query=eq.query,
        recall_at_k=recall_at_k,
        scope_violations=violations,
        latency_ms=latency_ms,
        retrieved_ids=retrieved_ids,
        expected_ids=eq.expected_ids,
    )


def run_eval(
    corpus: MemoryEvalCorpus,
    candidates: list[dict[str, Any]],
    k: int = 5,
) -> list[EvalReport]:
    """Evaluate a list of candidate Memory configurations against a frozen corpus.

    For each candidate, a fresh in-process storage is populated from the corpus
    (no disk I/O, no LLM calls, no embedder API calls). Recall is computed with
    a fixed clock so results are reproducible.

    Args:
        corpus: The frozen synthetic corpus with records and queries.
        candidates: List of ``Memory`` field dicts to compare, e.g.
            ``[{"semantic_weight": 0.7, "recency_weight": 0.1, ...}]``.
            Any field accepted by ``MemoryConfig`` can be included.
        k: Top-k cutoff for recall@k.

    Returns:
        One ``EvalReport`` per candidate, in the same order as ``candidates``.
        Results are for human review only -- nothing is written to any store.
    """
    storage = _build_storage(corpus)
    reports: list[EvalReport] = []

    for candidate in candidates:
        config_kwargs = {
            k_: v
            for k_, v in candidate.items()
            if k_ in MemoryConfig.model_fields
        }
        config = MemoryConfig(**config_kwargs)

        query_results = [
            _eval_query(eq, storage, config, k, corpus.fixed_now)
            for eq in corpus.queries
        ]
        reports.append(EvalReport(candidate=candidate, query_results=query_results))

    return reports
