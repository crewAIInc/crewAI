"""Regression tests for KnowledgeConfig field validation."""

from __future__ import annotations

import pytest
from crewai.knowledge.knowledge_config import KnowledgeConfig
from pydantic import ValidationError


@pytest.mark.parametrize("results_limit", [0, -1, -100])
def test_results_limit_must_be_positive(results_limit: int):
    with pytest.raises(ValidationError, match="results_limit"):
        KnowledgeConfig(results_limit=results_limit)


@pytest.mark.parametrize(
    "score_threshold", [-0.5, 1.5, float("nan"), float("inf"), float("-inf")]
)
def test_score_threshold_must_be_within_unit_interval(score_threshold: float):
    with pytest.raises(ValidationError, match="score_threshold"):
        KnowledgeConfig(score_threshold=score_threshold)


def test_valid_values_and_defaults_are_accepted():
    assert KnowledgeConfig().results_limit == 5
    assert KnowledgeConfig().score_threshold == 0.6
    config = KnowledgeConfig(results_limit=1, score_threshold=0.0)
    assert config.results_limit == 1
    assert KnowledgeConfig(score_threshold=1.0).score_threshold == 1.0
