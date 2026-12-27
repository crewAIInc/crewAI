"""Regression coverage for array-valued single-text embedding batches."""

from typing import Any

import numpy as np
import pytest

from crewai.memory.types import embed_text


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (np.array([[0.25, 0.75]]), [0.25, 0.75]),
        (np.array([[0.0]]), [0.0]),
        ([], []),
        (None, []),
        ([[0.25, 0.75]], [0.25, 0.75]),
    ],
)
def test_embed_text_accepts_array_batches(
    result: Any, expected: list[float]
) -> None:
    assert embed_text(lambda texts: result, "hello") == expected


def test_embed_texts_pairs_embeddings_with_non_empty_texts() -> None:
    from crewai.memory.types import embed_texts

    assert embed_texts(lambda texts: [[0.1], [0.2]], ["a", " ", "b"]) == [
        [0.1],
        [],
        [0.2],
    ]


@pytest.mark.parametrize(
    "result",
    [None, [], [[0.1]], [[0.1], [0.2], [0.3]]],
)
def test_embed_texts_rejects_embedding_count_mismatch(result: Any) -> None:
    from crewai.memory.types import embed_texts

    with pytest.raises(ValueError, match="one embedding per text"):
        embed_texts(lambda texts: result, ["a", "b"])
