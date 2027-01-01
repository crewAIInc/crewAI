"""Behavioral regression tests for ordered memory deduplication."""

from __future__ import annotations

import math
import random

import pytest

from crewai.memory.encoding_flow import EncodingFlow, ItemState
from crewai.memory.types import MemoryConfig


def _deduplicate(
    embeddings: list[list[float]],
    threshold: float = 0.98,
    pre_dropped: tuple[int, ...] = (),
) -> tuple[list[bool], int]:
    flow = EncodingFlow(
        storage=None,
        llm=None,
        embedder=None,
        config=MemoryConfig(batch_dedup_threshold=threshold),
    )
    flow.state.items = [
        ItemState(embedding=embedding, dropped=index in pre_dropped)
        for index, embedding in enumerate(embeddings)
    ]
    flow.intra_batch_dedup()
    return [item.dropped for item in flow.state.items], flow.state.items_dropped_dedup


@pytest.mark.parametrize(
    ("embeddings", "threshold", "pre_dropped", "expected"),
    [
        ([], 0.98, (), ([], 0)),
        ([[1.0]], 0.98, (), ([False], 0)),
        ([[1.0, 0.0]] * 3, 0.98, (), ([False, True, True], 2)),
        ([[1.0, 0.0], [0.0, 1.0]], 0.98, (), ([False, False], 0)),
        ([[1.0], [], [1.0]], 0.98, (), ([False, False, True], 1)),
        ([[1.0], [1.0, 2.0]], 0.0, (), ([False, True], 1)),
        ([[0.0], [1.0]], 0.0, (), ([False, True], 1)),
        ([[0.0], [1.0]], 0.98, (), ([False, False], 0)),
        ([[1.0], [1.0], [1.0]], 0.98, (0,), ([True, False, True], 1)),
        ([[1.0], [1.0]], 1.0, (), ([False, True], 1)),
        ([[math.nan], [1.0]], 0.98, (), ([False, False], 0)),
        ([[math.inf], [1.0]], 0.98, (), ([False, False], 0)),
        ([[1e-200], [1e-200]], 0.98, (), ([False, False], 0)),
    ],
)
def test_deduplication_cases(
    embeddings: list[list[float]],
    threshold: float,
    pre_dropped: tuple[int, ...],
    expected: tuple[list[bool], int],
) -> None:
    """Retain the original first-survivor behavior and edge cases."""
    assert _deduplicate(embeddings, threshold, pre_dropped) == expected


def test_dropped_middle_item_cannot_suppress_later_item() -> None:
    """Near matches need not form an equivalence relation."""
    vectors = [[math.cos(angle), math.sin(angle)] for angle in (0, 0.15, 0.30)]
    assert _deduplicate(vectors) == ([False, True, False], 1)


def test_randomized_batches_match_original_cosine() -> None:
    """Compare decisions with the unchanged public cosine helper."""
    rng = random.Random(416)
    for _ in range(120):
        n = rng.randrange(2, 18)
        width = rng.choice((1, 2, 8, 32))
        embeddings = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(n)]
        if rng.random() < 0.5:
            embeddings[-1] = embeddings[0].copy()
        if rng.random() < 0.2:
            embeddings[1] = []
        if rng.random() < 0.2:
            embeddings[-1] = embeddings[-1][:-1]
        threshold = rng.choice((0.0, 0.5, 0.98, 1.0))
        pre_dropped = (0,) if rng.random() < 0.2 else ()

        expected = [index in pre_dropped for index in range(n)]
        for j in range(1, n):
            if expected[j] or not embeddings[j]:
                continue
            for i in range(j):
                if expected[i] or not embeddings[i]:
                    continue
                similarity = EncodingFlow._cosine_similarity(
                    embeddings[i], embeddings[j]
                )
                if similarity >= threshold:
                    expected[j] = True
                    break

        actual, count = _deduplicate(embeddings, threshold, pre_dropped)
        assert actual == expected
        assert count == sum(expected) - len(pre_dropped)
