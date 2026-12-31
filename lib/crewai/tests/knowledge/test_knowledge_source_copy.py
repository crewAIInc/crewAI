"""Tests that copied agents and crews do not share knowledge source state."""

from collections.abc import Callable
import threading
from typing import Any
from unittest.mock import patch

import pytest

from crewai import Agent, Crew, Task
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.storage.knowledge_storage import KnowledgeStorage


class ClientBackedSource(StringKnowledgeSource):
    """Source holding a live handle that cannot be deep-copied."""

    client: Any = None


def _agent(**kwargs: Any) -> Agent:
    return Agent(
        role="Researcher", goal="Research", backstory="Curious", llm="gpt-4o", **kwargs
    )


def _agent_with(source: StringKnowledgeSource) -> Agent:
    agent = _agent(knowledge_sources=[source])
    agent.set_knowledge()
    return agent


def _crew_with(source: StringKnowledgeSource) -> Crew:
    agent = _agent()
    task = Task(description="Research", expected_output="Notes", agent=agent)
    return Crew(agents=[agent], tasks=[task], knowledge_sources=[source])


def _load(owner: Agent | Crew) -> None:
    """Load an agent's sources as kickoff does; a crew loads them when built."""
    if isinstance(owner, Agent):
        owner.set_knowledge()


@pytest.fixture(autouse=True)
def _no_vector_store_writes():
    with patch.object(KnowledgeStorage, "save"):
        yield


@pytest.fixture(params=[_agent_with, _crew_with], ids=["agent", "crew"])
def build(request: pytest.FixtureRequest) -> Callable[..., Agent | Crew]:
    return request.param


def test_loading_a_copy_leaves_the_original_chunks_unchanged(build) -> None:
    source = StringKnowledgeSource(content="Red is a color.")
    original = build(source)

    _load(original.copy())

    assert source.chunks == ["Red is a color."]


def test_copy_does_not_duplicate_chunks(build) -> None:
    original = build(StringKnowledgeSource(content="Red is a color."))

    copied = original.copy()
    _load(copied)

    assert copied.knowledge_sources[0].chunks == ["Red is a color."]


def test_changing_copied_metadata_leaves_the_original_unchanged(build) -> None:
    source = StringKnowledgeSource(content="Red.", metadata={"tags": ["a"]})

    copied = build(source).copy()
    copied.knowledge_sources[0].metadata["tags"].append("b")

    assert source.metadata == {"tags": ["a"]}


def test_copy_supports_sources_with_uncopyable_clients(build) -> None:
    lock = threading.Lock()
    source = ClientBackedSource(content="Red.", client=lock)

    copied = build(source).copy()

    assert copied.knowledge_sources[0].client is lock


def test_copy_supports_storage_with_uncopyable_handles(build) -> None:
    source = StringKnowledgeSource(content="Red.")
    original = build(source)
    source.storage._lock = threading.Lock()

    copied = original.copy()

    assert copied.knowledge_sources[0] is not source
