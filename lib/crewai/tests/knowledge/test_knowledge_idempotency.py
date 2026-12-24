"""set_knowledge() must not duplicate chunks when called more than once."""

import pytest
from unittest.mock import MagicMock, patch

from crewai.agent.core import CrewAgent
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource


@patch("crewai.knowledge.storage.knowledge_storage.KnowledgeStorage")
def test_set_knowledge_called_twice_adds_sources_once(mock_storage_cls):
    storage_instance = mock_storage_cls.return_value
    storage_instance.save = MagicMock()

    source = StringKnowledgeSource(content="The sky is blue.")
    agent = CrewAgent(
        role="researcher",
        goal="answer questions",
        backstory="a helpful researcher",
        knowledge_sources=[source],
    )

    agent.set_knowledge()
    first_save_count = storage_instance.save.call_count

    agent.set_knowledge()
    assert storage_instance.save.call_count == first_save_count, (
        "set_knowledge() called add_sources() again on the second invocation, "
        "which would duplicate all embedded chunks in the vector store"
    )


@patch("crewai.knowledge.storage.knowledge_storage.KnowledgeStorage")
def test_set_knowledge_retries_after_add_sources_failure(mock_storage_cls):
    storage_instance = mock_storage_cls.return_value
    storage_instance.save = MagicMock(side_effect=[ValueError("storage hiccup"), None])

    source = StringKnowledgeSource(content="The sky is blue.")
    agent = CrewAgent(
        role="researcher",
        goal="answer questions",
        backstory="a helpful researcher",
        knowledge_sources=[source],
    )

    with pytest.raises(ValueError, match="Invalid Knowledge Configuration"):
        agent.set_knowledge()

    assert agent.knowledge is None, (
        "knowledge must stay None after a failed add_sources() "
        "so a retry can rebuild from scratch"
    )

    storage_instance.save.side_effect = None
    agent.set_knowledge()
    assert agent.knowledge is not None, (
        "second set_knowledge() must succeed after the transient failure"
    )
