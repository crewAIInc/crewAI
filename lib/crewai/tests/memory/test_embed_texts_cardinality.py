"""Regression coverage for invalid embedding batch sizes."""

import pytest

from crewai.memory.types import embed_texts


@pytest.mark.parametrize("result", [[], [[0.2]], [[0.2], [0.4], [0.6]]])
def test_embed_texts_rejects_mismatched_batch(result: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="Embedder returned"):
        embed_texts(lambda texts: result, ["first", " ", "second"])


def test_embed_texts_preserves_blank_positions() -> None:
    calls: list[list[str]] = []

    def embed(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[0.2], [0.4]]

    assert embed_texts(embed, ["first", " ", "second"]) == [[0.2], [], [0.4]]
    assert calls == [["first", "second"]]


def test_embed_texts_skips_all_blank_batch() -> None:
    def embed(texts: list[str]) -> list[list[float]]:
        pytest.fail("embedder must not be called for blank inputs")

    assert embed_texts(embed, ["", " "]) == [[], []]
