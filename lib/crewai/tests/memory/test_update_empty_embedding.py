"""A failed re-embedding must not persist new text with an old vector."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory


@pytest.mark.parametrize("response", [[], [[]]])
def test_empty_reembedding_preserves_original_record(
    tmp_path: Path, response: list[list[float]]
) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    original = MemoryRecord(content="original", embedding=[1.0, 0.0])
    storage.save([original])
    memory = Memory(storage=storage, llm=Mock(), embedder=Mock(return_value=response))

    with pytest.raises(ValueError, match="embedding"):
        memory.update(original.id, content="replacement")

    assert storage.get_record(original.id) == original


def test_successful_reembedding_replaces_text_and_vector(tmp_path: Path) -> None:
    storage = LanceDBStorage(path=tmp_path / "memory", vector_dim=2, compact_every=0)
    original = MemoryRecord(content="original", embedding=[1.0, 0.0])
    storage.save([original])
    memory = Memory(storage=storage, llm=Mock(), embedder=lambda texts: [[0.0, 1.0]])

    updated = memory.update(original.id, content="replacement")

    assert updated.content == "replacement"
    assert storage.get_record(original.id).embedding == [0.0, 1.0]
