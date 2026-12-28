"""Overlapping kickoffs must not mix rows in latest_kickoff_task_outputs."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any

import pytest
from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from crewai_core.paths import db_storage_path

_TOPIC = re.compile(r"topic-\w+")


class _TopicStub(BaseLLM):
    """Answers with the topic words in its prompt and records what it saw."""

    def __init__(self, barrier: threading.Barrier | None = None) -> None:
        super().__init__(model="stub")
        object.__setattr__(self, "seen", [])
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "_barrier", barrier)

    def call(self, messages: Any, **kwargs: Any) -> str:
        # Hold both crews' first prompt until both kickoffs are under way, so
        # the test exercises overlapping kickoffs even on a fast machine.
        if self._barrier is not None:
            barrier, self._barrier = self._barrier, None
            barrier.wait()
        text = (
            messages
            if isinstance(messages, str)
            else "\n".join(str(message.get("content")) for message in messages)
        )
        time.sleep(0.1)
        topics = ",".join(dict.fromkeys(_TOPIC.findall(text)))
        with self._lock:
            self.seen.append(topics)
        return f"Thought: I now can give a great answer\nFinal Answer: notes on {topics}"

    async def acall(self, messages: Any, **kwargs: Any) -> str:
        return self.call(messages, **kwargs)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192


def _build_crew(stub: _TopicStub) -> Crew:
    researcher = Agent(role="Researcher", goal="g", backstory="b", llm=stub)
    writer = Agent(role="Writer", goal="g", backstory="b", llm=stub)
    collect = Task(
        description="Collect facts about {topic}",
        expected_output="bullets",
        agent=researcher,
    )
    summarise = Task(
        description="Write a summary",
        expected_output="text",
        agent=writer,
        context=[collect],
    )
    return Crew(agents=[researcher, writer], tasks=[collect, summarise])


def _table_rows() -> list[tuple[int, str | None]]:
    db_path = Path(db_storage_path()) / "latest_kickoff_task_outputs.db"
    with sqlite3.connect(db_path) as conn:
        return [
            (row[0], json.loads(row[1]).get("topic"))
            for row in conn.execute(
                "SELECT task_index, inputs FROM latest_kickoff_task_outputs"
                " ORDER BY task_index"
            )
        ]


def _kickoff_together(
    crews: dict[str, Crew], gap: float
) -> tuple[dict[str, str], list[BaseException]]:
    results: dict[str, str] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(crews))

    def run(name: str, wait: float) -> None:
        try:
            barrier.wait()
            time.sleep(wait)
            results[name] = crews[name].kickoff(
                inputs={"topic": f"topic-{name}"}
            ).raw
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(name, gap if name == "B" else 0.0))
        for name in crews
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, errors


@pytest.mark.parametrize("gap", [0.0, 0.05])
def test_overlapping_kickoffs_do_not_mix_stored_task_outputs(gap: float) -> None:
    """Two crews kicked off together leave one run's rows, and replay stays in it."""
    barrier = threading.Barrier(2)
    stub_a, stub_b = _TopicStub(barrier), _TopicStub(barrier)
    crews = {"A": _build_crew(stub_a), "B": _build_crew(stub_b)}

    results, errors = _kickoff_together(crews, gap)

    assert errors == []
    assert results == {"A": "notes on topic-A", "B": "notes on topic-B"}

    rows = _table_rows()
    assert len(rows) == 2
    assert {topic for _, topic in rows} <= {"topic-A", "topic-B"}
    # Only the run that finished last has rows left.
    assert len({topic for _, topic in rows}) == 1

    stub_a.seen.clear()
    crew_a = crews["A"]
    try:
        replayed = crew_a.replay(str(crew_a.tasks[1].id))
    except ValueError as exc:
        assert "not found" in str(exc)
    else:
        assert "notes on topic-A" in replayed.raw
        assert stub_a.seen
        assert all("topic-B" not in seen for seen in stub_a.seen)
    # A replay never leaves rows of both runs behind.
    assert len({topic for _, topic in _table_rows()}) == 1


def test_serial_kickoffs_keep_only_the_last_run() -> None:
    stub_a, stub_b = _TopicStub(), _TopicStub()
    crew_a, crew_b = _build_crew(stub_a), _build_crew(stub_b)

    crew_a.kickoff(inputs={"topic": "topic-A"})
    crew_b.kickoff(inputs={"topic": "topic-B"})

    assert _table_rows() == [(0, "topic-B"), (1, "topic-B")]
