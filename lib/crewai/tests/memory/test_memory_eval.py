"""Tests for the offline memory evaluation recipe."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from pydantic import ValidationError
import pytest

from crewai.memory.analyze import QueryAnalysis
from crewai.memory.eval import (
    MemoryEvalCorpus,
    MemoryEvalQuery,
    MemoryEvalReport,
    run_eval,
)
from crewai.memory.types import MemoryRecord


NOW = datetime(2024, 6, 1)
SEMANTIC_ONLY = {"semantic_weight": 1.0, "recency_weight": 0.0, "importance_weight": 0.0}
RECENCY_ONLY = {"semantic_weight": 0.0, "recency_weight": 1.0, "importance_weight": 0.0}


def _record(id_: str, content: str, scope: str = "/team", age_days: int = 0) -> MemoryRecord:
    created_at = NOW - timedelta(days=age_days)
    return MemoryRecord(id=id_, content=content, scope=scope, created_at=created_at)


def _corpus(**overrides: Any) -> MemoryEvalCorpus:
    fields: dict[str, Any] = {
        "records": [
            _record("postgres", "database is postgres", age_days=300),
            _record("deploys", "deploys run on friday", age_days=1),
        ],
        "tuning_queries": [
            MemoryEvalQuery(query="which database", expected_ids=["postgres"])
        ],
        "held_out_queries": [
            MemoryEvalQuery(query="when do deploys run", expected_ids=["deploys"])
        ],
        "now": NOW,
    }
    return MemoryEvalCorpus(**(fields | overrides))


def _without_latency(reports: list[MemoryEvalReport]) -> list[dict[str, Any]]:
    skip = {"mean_latency_ms"}
    return [
        report.model_dump(exclude={"tuning": skip, "held_out": skip})
        for report in reports
    ]


def test_weights_change_recall_on_each_query_set() -> None:
    semantic, recency = run_eval(_corpus(), [SEMANTIC_ONLY, RECENCY_ONLY], k=1)

    assert (semantic.tuning.recall_at_k, semantic.held_out.recall_at_k) == (1.0, 1.0)
    assert (recency.tuning.recall_at_k, recency.held_out.recall_at_k) == (0.0, 1.0)


def test_recall_counts_the_share_of_expected_records_found() -> None:
    query = MemoryEvalQuery(query="database", expected_ids=["postgres", "deploys"])

    [report] = run_eval(_corpus(tuning_queries=[query]), [SEMANTIC_ONLY], k=1)

    assert report.tuning.recall_at_k == 0.5


def test_recency_is_measured_from_the_corpus_clock() -> None:
    """A record that is fresh at ``now`` is confident enough to skip exploring."""
    corpus = _corpus(records=[_record("postgres", "database"), _record("deploys", "x")])

    [report] = run_eval(corpus, [RECENCY_ONLY])

    assert report.tuning.explorations == 0


@pytest.mark.parametrize("budget", [0, 1, 3])
def test_explorations_follow_the_budget_when_confidence_is_low(budget: int) -> None:
    candidate = {
        "confidence_threshold_high": 1.0,
        "confidence_threshold_low": 1.0,
        "exploration_budget": budget,
    }

    [report] = run_eval(_corpus(), [candidate])

    assert report.tuning.explorations == budget


def test_scripted_analysis_drives_the_complex_query_threshold() -> None:
    analysis = QueryAnalysis(complexity="complex", recall_queries=["database"])
    query = MemoryEvalQuery(
        query="which database", expected_ids=["postgres"], analysis=analysis
    )
    shared = {"query_analysis_threshold": 0, "confidence_threshold_low": 0.0}

    strict, lenient = run_eval(
        _corpus(tuning_queries=[query]),
        [
            {**shared, "complex_query_threshold": 1.0},
            {**shared, "complex_query_threshold": 0.0},
        ],
    )

    assert (strict.tuning.explorations, lenient.tuning.explorations) == (1, 0)


def test_results_outside_the_query_scope_are_violations() -> None:
    records = [
        _record("postgres", "database is postgres", scope="/team/data"),
        _record("deploys", "deploys run on friday", scope="/other"),
    ]
    inside = MemoryEvalQuery(query="database", expected_ids=["postgres"], scope="/team")
    outside = MemoryEvalQuery(
        query="deploys",
        expected_ids=["deploys"],
        scope="/team",
        analysis=QueryAnalysis(suggested_scopes=["/other"], recall_queries=["deploys"]),
    )
    corpus = _corpus(
        records=records, tuning_queries=[inside], held_out_queries=[outside]
    )

    [report] = run_eval(corpus, [{"query_analysis_threshold": 0}])

    assert report.tuning.scope_violations == 0
    assert report.held_out.scope_violations == 1


def test_results_are_reproducible_and_leave_the_corpus_unchanged() -> None:
    corpus = _corpus()
    before = corpus.model_copy(deep=True)

    first = run_eval(corpus, [{}, SEMANTIC_ONLY])
    second = run_eval(corpus, [{}, SEMANTIC_ONLY])

    assert _without_latency(first) == _without_latency(second)
    assert corpus == before


@pytest.mark.parametrize(
    "candidate",
    [{"semantic_wieght": 0.5}, {"consolidation_limit": 3}, {"semantic_weight": 1.5}],
    ids=["typo", "not_a_recall_setting", "out_of_range"],
)
def test_invalid_candidates_are_rejected(candidate: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        run_eval(_corpus(), [candidate])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "held_out_queries": [
                    MemoryEvalQuery(query="which database", expected_ids=["postgres"])
                ]
            },
            "held out",
        ),
        (
            {"tuning_queries": [MemoryEvalQuery(query="q", expected_ids=["missing"])]},
            "missing",
        ),
        ({"records": [_record("a", "x"), _record("a", "y")]}, "unique"),
        ({"records": [MemoryRecord(id="postgres", content="x")]}, "created_at"),
    ],
    ids=["overlapping_queries", "unknown_id", "duplicate_id", "implicit_created_at"],
)
def test_inconsistent_corpus_is_rejected(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _corpus(**overrides)
