"""Concurrent kickoffs of one Flow instance (issue #11624)."""

import asyncio
import threading

import pytest

from crewai.flow import Flow, listen, start


class _NotesFlow(Flow):
    @start()
    async def read_topic(self):
        return self.state["topic"]

    @listen(read_topic)
    async def write_note(self, topic):
        await asyncio.sleep(0.01)
        return f"note for {topic}"


@pytest.mark.asyncio
async def test_overlapping_kickoff_async_on_same_instance_raises():
    started = asyncio.Event()
    release = asyncio.Event()

    class GateFlow(Flow):
        @start()
        async def wait(self):
            started.set()
            await release.wait()
            return "first"

    flow = GateFlow()
    first = asyncio.create_task(flow.kickoff_async())
    await asyncio.wait_for(started.wait(), timeout=5)

    # On main this second kickoff runs anyway and the first run can return
    # the second run's output or None; with the fix it is rejected.
    with pytest.raises(RuntimeError, match="already running"):
        await flow.kickoff_async()

    release.set()
    assert await asyncio.wait_for(first, timeout=5) == "first"


@pytest.mark.asyncio
async def test_overlapping_kickoff_does_not_reach_second_runs_methods():
    started = asyncio.Event()
    release = asyncio.Event()
    topics = []

    class RecordingFlow(Flow):
        @start()
        async def read_topic(self):
            topics.append(self.state["topic"])
            if self.state["topic"] == "A":
                started.set()
                await release.wait()
            return f"note for {self.state['topic']}"

    flow = RecordingFlow()
    first = asyncio.create_task(flow.kickoff_async(inputs={"topic": "A"}))
    await asyncio.wait_for(started.wait(), timeout=5)

    from crewai.flow import FlowAlreadyRunningError

    with pytest.raises(FlowAlreadyRunningError):
        await flow.kickoff_async(inputs={"topic": "B"})

    release.set()
    assert await asyncio.wait_for(first, timeout=5) == "note for A"
    assert topics == ["A"]


@pytest.mark.asyncio
async def test_kickoff_async_allowed_after_previous_run_finishes():
    flow = _NotesFlow()
    assert await flow.kickoff_async(inputs={"topic": "A"}) == "note for A"
    assert await flow.kickoff_async(inputs={"topic": "B"}) == "note for B"


@pytest.mark.asyncio
async def test_separate_instances_kick_off_concurrently():
    flow_a, flow_b = _NotesFlow(), _NotesFlow()
    out = await asyncio.gather(
        flow_a.kickoff_async(inputs={"topic": "A"}),
        flow_b.kickoff_async(inputs={"topic": "B"}),
    )
    assert out == ["note for A", "note for B"]


@pytest.mark.asyncio
async def test_kickoff_async_slot_released_after_failed_run():
    class FlakyFlow(Flow):
        attempts = 0

        @start()
        async def run(self):
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise ValueError("boom")
            return f"ok {self.state['topic']}"

    flow = FlakyFlow()
    with pytest.raises(ValueError, match="boom"):
        await flow.kickoff_async(inputs={"topic": "A"})
    assert await flow.kickoff_async(inputs={"topic": "B"}) == "ok B"


@pytest.mark.asyncio
async def test_nested_kickoff_from_a_running_method_is_allowed():
    class ReentrantFlow(Flow):
        @start()
        async def begin(self):
            if getattr(self, "_reentered", False):
                return "inner"
            self._reentered = True
            await self.kickoff_async()
            return "outer"

    flow = ReentrantFlow()
    assert await flow.kickoff_async() == "outer"


def test_concurrent_kickoff_from_another_thread_raises():
    started = threading.Event()
    release = threading.Event()

    class SlowFlow(Flow):
        @start()
        def slow(self):
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError("release not set")
            return "first"

    flow = SlowFlow()
    result: list[object] = []
    worker = threading.Thread(target=lambda: result.append(flow.kickoff()))
    worker.start()
    assert started.wait(timeout=10)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            flow.kickoff()
    finally:
        release.set()
        worker.join(timeout=10)
    assert result == ["first"]
