"""Repeated saves of a string source should only submit the current content."""

from unittest.mock import Mock

from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.storage.base_knowledge_storage import BaseKnowledgeStorage
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("async_first", [False, True])
async def test_reusing_a_source_replaces_its_chunk_snapshot(async_first: bool) -> None:
    storage = Mock(spec=BaseKnowledgeStorage)
    source = StringKnowledgeSource(content="first", storage=storage)
    if async_first:
        await source.aadd()
    else:
        source.add()

    source.content = "second"
    if async_first:
        source.add()
    else:
        await source.aadd()

    assert source.chunks == ["second"]
    storage.save.assert_called_once_with(["second" if async_first else "first"])
    storage.asave.assert_awaited_once_with(["first" if async_first else "second"])


def test_retry_after_a_storage_error_does_not_duplicate_chunks() -> None:
    storage = Mock(spec=BaseKnowledgeStorage)
    storage.save.side_effect = [RuntimeError("offline"), None]
    source = StringKnowledgeSource(content="retry", storage=storage)

    with pytest.raises(RuntimeError, match="offline"):
        source.add()
    source.add()

    storage.save.assert_called_with(["retry"])


def test_repeated_chunks_in_the_current_text_are_not_deduplicated() -> None:
    storage = Mock(spec=BaseKnowledgeStorage)
    source = StringKnowledgeSource(
        content="abcabc", chunk_size=3, chunk_overlap=0, storage=storage
    )

    source.add()
    source.add()

    storage.save.assert_called_with(["abc", "abc"])
