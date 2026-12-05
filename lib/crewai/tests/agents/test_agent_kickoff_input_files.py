"""Files given to ``Agent.kickoff`` that the model cannot take natively."""

from typing import Any

import pytest

from crewai import Agent
from crewai.llms.base_llm import BaseLLM


pytest.importorskip("crewai_files")

from crewai_files import FileBytes, ImageFile, TextFile


class ReadingLLM(BaseLLM):
    """Calls ``read_file`` once when the prompt offers it, then answers."""

    seen: list[str] = []

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        # Only the content: "files" is dropped before a real provider request.
        self.seen.append("\n".join(str(m["content"]) for m in messages))
        if len(self.seen) == 1 and "read_file" in self.seen[0]:
            return 'Thought: read it\nAction: read_file\nAction Input: {"file_name": "data"}'
        return "Thought: done\nFinal Answer: ok"

    def supports_multimodal(self) -> bool:
        return True


def _agent(llm: BaseLLM) -> Agent:
    return Agent(role="Analyst", goal="Analyze", backstory="Analyst", llm=llm)


def _csv() -> TextFile:
    return TextFile(
        source=FileBytes(data=b"name,value\nmarker_42,1\n", filename="data.csv")
    )


def test_kickoff_lets_the_agent_read_a_file_the_provider_does_not_take() -> None:
    llm = ReadingLLM(model="gpt-5", provider="openai", seen=[])

    _agent(llm).kickoff("Summarize", input_files={"data": _csv()})

    assert "data.csv" in llm.seen[0]
    assert "marker_42" in llm.seen[-1]


def test_kickoff_reads_files_attached_to_the_request_message() -> None:
    llm = ReadingLLM(model="gpt-5", provider="openai", seen=[])

    _agent(llm).kickoff(
        [{"role": "user", "content": "Summarize", "files": {"data": _csv()}}]
    )

    assert "marker_42" in llm.seen[-1]


@pytest.mark.asyncio
async def test_kickoff_async_lets_the_agent_read_the_file() -> None:
    llm = ReadingLLM(model="gpt-5", provider="openai", seen=[])

    await _agent(llm).kickoff_async("Summarize", input_files={"data": _csv()})

    assert "marker_42" in llm.seen[-1]


def test_kickoff_offers_no_file_tool_for_a_file_the_provider_takes() -> None:
    llm = ReadingLLM(model="gpt-5", provider="openai", seen=[])
    png = b"\x89PNG\r\n\x1a\n" + bytes(32)

    _agent(llm).kickoff(
        "Describe",
        input_files={"data": ImageFile(source=FileBytes(data=png, filename="a.png"))},
    )

    assert "read_file" not in llm.seen[0]


def test_kickoff_does_not_replay_a_previous_kickoffs_file() -> None:
    llm = ReadingLLM(model="gpt-5", provider="openai", seen=[])
    agent = Agent(
        role="Analyst", goal="Analyze", backstory="Analyst", llm=llm, cache=True
    )
    agent.kickoff("Summarize", input_files={"data": _csv()})
    llm.seen.clear()
    other = TextFile(
        source=FileBytes(data=b"name,value\nother_7,2\n", filename="data.csv")
    )

    agent.kickoff("Summarize", input_files={"data": other})

    assert "other_7" in llm.seen[-1]
    assert "marker_42" not in llm.seen[-1]
