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
