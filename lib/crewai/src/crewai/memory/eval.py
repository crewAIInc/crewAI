"""Offline evaluation recipe for memory scoring and exploration settings.

Compares candidate settings by running the production recall flow on a frozen
corpus, with a fixed clock, a deterministic embedder and scripted LLM answers.
Records live in a temporary store, so no real memory is read or changed, and
the reports are for a person to review: no setting is applied.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import hashlib
import math
import re
import tempfile
import time
from typing import Any, Final

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from crewai.memory.analyze import QueryAnalysis
from crewai.memory.recall_flow import RecallFlow
from crewai.memory.storage.backend import StorageBackend
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryConfig, MemoryRecord, embed_texts
from crewai.memory.unified_memory import Memory


Embedder = Callable[[list[str]], Any]

_EMBEDDING_DIM: Final = 256

_RECALL_SETTINGS: Final = frozenset(
    {
        "semantic_weight",
        "recency_weight",
        "importance_weight",
        "recency_half_life_days",
        "confidence_threshold_high",
        "confidence_threshold_low",
        "complex_query_threshold",
        "exploration_budget",
        "query_analysis_threshold",
    }
)


def word_overlap_embedder(texts: list[str]) -> list[list[float]]:
    """Embed texts so that similarity grows with the words they share.

    A deterministic stand-in for a real embedding model: it needs no network,
    but knows nothing about synonyms or word order.
    """
    vectors: list[list[float]] = []
    for text in texts:
        vector = [0.0] * _EMBEDDING_DIM
        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % _EMBEDDING_DIM] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        vectors.append([value / norm for value in vector])
    return vectors


class MemoryEvalQuery(BaseModel):
    """A query and the records it should recall."""

    query: str = Field(min_length=1)
    expected_ids: list[str] = Field(min_length=1)
    scope: str | None = Field(
        default=None,
        description="Scope to search. Results outside it count as violations.",
    )
    analysis: QueryAnalysis | None = Field(
        default=None,
        description=(
            "Scripted LLM analysis, used when the query is at least "
            "query_analysis_threshold characters long."
        ),
    )


class MemoryEvalCorpus(BaseModel):
    """Frozen records and queries that every candidate is evaluated on."""

    records: list[MemoryRecord] = Field(min_length=1)
    tuning_queries: list[MemoryEvalQuery] = Field(min_length=1)
    held_out_queries: list[MemoryEvalQuery] = Field(
        min_length=1,
        description="Queries kept apart from tuning, to check a chosen candidate.",
    )
    now: datetime = Field(description="Fixed time used for recency scoring.")

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        ids = {record.id for record in self.records}
        if len(ids) != len(self.records):
            raise ValueError("Record ids must be unique.")
        if any("created_at" not in record.model_fields_set for record in self.records):
            raise ValueError("Every record needs an explicit created_at.")

        queries = [*self.tuning_queries, *self.held_out_queries]
        unknown = {id_ for query in queries for id_ in query.expected_ids} - ids
        if unknown:
            raise ValueError(f"Expected ids not in records: {sorted(unknown)}")

        tuning = {query.query for query in self.tuning_queries}
        shared = tuning & {query.query for query in self.held_out_queries}
        if shared:
            raise ValueError(f"Queries both tuned on and held out: {sorted(shared)}")
        return self


class MemoryEvalMetrics(BaseModel):
    """Results of one candidate on one set of queries."""

    recall_at_k: float = Field(description="Mean share of expected records recalled.")
    scope_violations: int = Field(description="Results outside their query's scope.")
    explorations: int = Field(description="LLM-driven exploration rounds run.")
    mean_latency_ms: float = Field(
        description="Mean recall time. Excludes real embedding and LLM latency."
    )


class MemoryEvalReport(BaseModel):
    """A candidate's settings and results, for human review."""

    candidate: dict[str, int | float]
    tuning: MemoryEvalMetrics
    held_out: MemoryEvalMetrics


class _ScriptedLLM:
    """Answers the recall flow's LLM calls without a model."""

    def __init__(self, analysis: QueryAnalysis) -> None:
        self._analysis = analysis

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages: Any, response_model: Any = None) -> QueryAnalysis | str:
        return self._analysis if response_model is QueryAnalysis else ""


def _candidate_config(
    candidate: dict[str, float], storage: StorageBackend, now: datetime
) -> MemoryConfig:
    """Resolve a candidate as ``Memory`` would, on a fixed clock."""
    unknown = candidate.keys() - _RECALL_SETTINGS
    if unknown:
        raise ValueError(f"Not recall settings: {sorted(unknown)}")
    memory = Memory.model_validate({**candidate, "storage": storage, "read_only": True})
    return memory._config.model_copy(update={"now": now})


def _is_within(scope: str, parent: str | None) -> bool:
    root = (parent or "/").rstrip("/")
    return scope == root or scope.startswith(f"{root}/")


def _evaluate(
    queries: list[MemoryEvalQuery],
    config: MemoryConfig,
    storage: StorageBackend,
    embedder: Embedder,
    k: int,
) -> MemoryEvalMetrics:
    recall = 0.0
    violations = 0
    explorations = 0
    elapsed = 0.0
    for query in queries:
        analysis = query.analysis or QueryAnalysis(recall_queries=[query.query])
        flow = RecallFlow(storage, _ScriptedLLM(analysis), embedder, config)
        start = time.perf_counter()
        flow.kickoff(inputs={"query": query.query, "scope": query.scope, "limit": k})
        elapsed += time.perf_counter() - start

        records = [match.record for match in flow.state.final_results]
        expected = set(query.expected_ids)
        recall += len(expected & {record.id for record in records}) / len(expected)
        violations += sum(
            not _is_within(record.scope, query.scope) for record in records
        )
        explorations += config.exploration_budget - flow.state.exploration_budget

    return MemoryEvalMetrics(
        recall_at_k=recall / len(queries),
        scope_violations=violations,
        explorations=explorations,
        mean_latency_ms=elapsed * 1000 / len(queries),
    )


def run_eval(
    corpus: MemoryEvalCorpus,
    candidates: list[dict[str, float]],
    k: int = 5,
    embedder: Embedder = word_overlap_embedder,
) -> list[MemoryEvalReport]:
    """Evaluate candidate recall settings on a frozen corpus.

    Args:
        corpus: Records, tuning queries, held-out queries and the fixed clock.
        candidates: Settings to compare, named as on ``Memory``. Omitted
            settings keep their ``Memory`` defaults, so ``{}`` is the baseline.
        k: Number of results recalled per query.
        embedder: Embedding callable. The default is offline and deterministic.

    Returns:
        One report per candidate, in the order given.

    Raises:
        ValueError: If a candidate names an unknown setting or one is out of range.
    """
    embeddings = embed_texts(embedder, [record.content for record in corpus.records])
    records = [
        record.model_copy(update={"embedding": embedding})
        for record, embedding in zip(corpus.records, embeddings, strict=True)
    ]
    # Windows can't delete the store's files while it still holds them open.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        storage = LanceDBStorage(path=path, vector_dim=len(embeddings[0]))
        storage.save(records)
        reports: list[MemoryEvalReport] = []
        for candidate in candidates:
            config = _candidate_config(candidate, storage, corpus.now)
            tuning, held_out = (
                _evaluate(queries, config, storage, embedder, k)
                for queries in (corpus.tuning_queries, corpus.held_out_queries)
            )
            reports.append(
                MemoryEvalReport(
                    candidate={**candidate}, tuning=tuning, held_out=held_out
                )
            )
        return reports
