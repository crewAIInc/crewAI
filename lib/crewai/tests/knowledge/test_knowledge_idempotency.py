"""set_knowledge() must not duplicate chunks when called more than once."""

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
