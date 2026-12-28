"""Two kickoffs of one Crew at once each keep their own inputs."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import re
import threading
from typing import Any

from pydantic import PrivateAttr
import pytest

from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM


def prompt_text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    return "\n".join(str(m.get("content")) for m in messages)


def topics_in(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"topic-\w+", text)))


class Stub(BaseLLM):
    """Answers with the topics in its prompt.

    The first call waits until a second one arrives, so two runs meet in their
    first task. ``first_call`` tells the test when that run has started.
    """

    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _arrivals: int = PrivateAttr(default=0)
    _first_call: threading.Event = PrivateAttr(default_factory=threading.Event)
    _second_call: threading.Event = PrivateAttr(default_factory=threading.Event)

    def _answer(self, messages: Any) -> str:
        text = prompt_text(messages)
        with self._lock:
            self._arrivals += 1
            arrival = self._arrivals
        if arrival == 1:
            self._first_call.set()
            self._second_call.wait(10)
        elif arrival == 2:
            self._second_call.set()
        return (
            "Thought: I now can give a great answer\n"
            f"Final Answer: report on {','.join(topics_in(text))}"
        )

    def call(self, messages: Any, *_: Any, **__: Any) -> str:
        return self._answer(messages)

    async def acall(self, messages: Any, *_: Any, **__: Any) -> str:
        return await asyncio.to_thread(self._answer, messages)


def make_crew(llm: BaseLLM, agent_text: str = "") -> Crew:
    researcher = Agent(
        role=f"{agent_text}Researcher",
        goal="g",
        backstory="b",
        llm=llm,
    )
    writer = Agent(
        role=f"{agent_text}Writer",
        goal="g",
        backstory="b",
        llm=llm,
    )
    first = Task(
        description="Collect facts about {topic}",
        expected_output="bullets",
        agent=researcher,
    )
    second = Task(
        description="Summarise {topic}",
        expected_output="text",
        agent=writer,
        output_file="out/report-{topic}.md",
    )
    return Crew(agents=[researcher, writer], tasks=[first, second])


def kick_off_together(crew: Crew, stub: Stub) -> dict[str, Any]:
    """Kick off topic-A, then topic-B while A is in its first task."""
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(crew.kickoff, {"topic": "topic-A"})
        assert stub._first_call.wait(10), "the first run never started"
        second = pool.submit(crew.kickoff, {"topic": "topic-B"})
        return {
            "A": first.result(timeout=20),
            "B": second.result(timeout=20),
        }


def test_overlapping_kickoffs_each_answer_their_own_question_and_write_their_own_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    crew = make_crew(Stub(model="stub"))

    out = kick_off_together(crew, crew.agents[0].llm)  # type: ignore[arg-type]

    assert out["A"].raw == "report on topic-A"
    assert out["B"].raw == "report on topic-B"
    assert (tmp_path / "out/report-topic-A.md").read_text().strip() == (
        "report on topic-A"
    )
    assert (tmp_path / "out/report-topic-B.md").read_text().strip() == (
        "report on topic-B"
    )


@pytest.mark.parametrize("entry", ["kickoff_async", "akickoff"])
def test_overlapping_async_kickoffs_keep_their_own_inputs(
    entry: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    crew = make_crew(Stub(model="stub"))

    async def both() -> list[Any]:
        kickoff = getattr(crew, entry)
        return await asyncio.gather(
            kickoff(inputs={"topic": "topic-A"}),
            kickoff(inputs={"topic": "topic-B"}),
        )

    outputs = asyncio.run(both())

    assert sorted(o.raw for o in outputs) == [
        "report on topic-A",
        "report on topic-B",
    ]
    for name in ("A", "B"):
        written = (tmp_path / f"out/report-topic-{name}.md").read_text().strip()
        assert written == f"report on topic-{name}"


def test_an_overlapping_runs_inputs_stay_off_the_shared_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    crew = make_crew(Stub(model="stub"))

    kick_off_together(crew, crew.agents[0].llm)  # type: ignore[arg-type]

    assert crew.tasks[0].description == "Collect facts about topic-A"
    assert crew.tasks[1].description == "Summarise topic-A"
    assert crew.tasks[1].output_file == "out/report-topic-A.md"

    # The crew still takes inputs on a later run of its own.
    out_c = crew.kickoff(inputs={"topic": "topic-C"})
    assert out_c.raw == "report on topic-C"
    assert crew.tasks[1].description == "Summarise topic-C"
    assert crew.tasks[1].output_file == "out/report-topic-C.md"
    assert (tmp_path / "out/report-topic-C.md").read_text().strip() == (
        "report on topic-C"
    )


def test_overlapping_kickoffs_each_keep_their_own_agent_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    crew = make_crew(Stub(model="stub"), agent_text="{topic} ")

    out = kick_off_together(crew, crew.agents[0].llm)  # type: ignore[arg-type]

    assert [o.agent for o in out["A"].tasks_output] == [
        "topic-A Researcher",
        "topic-A Writer",
    ]
    assert [o.agent for o in out["B"].tasks_output] == [
        "topic-B Researcher",
        "topic-B Writer",
    ]
    assert out["A"].raw == "report on topic-A"
    assert out["B"].raw == "report on topic-B"
    assert crew.agents[0].role == "topic-A Researcher"


def test_serial_kickoffs_fill_the_shared_tasks_as_before(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    crew = make_crew(Stub(model="stub"))

    out_a = crew.kickoff(inputs={"topic": "topic-A"})

    assert out_a.raw == "report on topic-A"
    assert crew.tasks[1].description == "Summarise topic-A"
    assert crew.tasks[1].output_file == "out/report-topic-A.md"
    assert (tmp_path / "out/report-topic-A.md").read_text().strip() == (
        "report on topic-A"
    )

    out_b = crew.kickoff(inputs={"topic": "topic-B"})

    assert out_b.raw == "report on topic-B"
    assert crew.tasks[1].description == "Summarise topic-B"
    assert crew.tasks[1].output_file == "out/report-topic-B.md"
    assert (tmp_path / "out/report-topic-B.md").read_text().strip() == (
        "report on topic-B"
    )
