"""Regression tests for racing or_() producers that fail (#10953)."""

import asyncio

import pytest

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.flow_events import FlowFailedEvent, FlowFinishedEvent
from crewai.flow.flow import Flow, listen, or_, start


@pytest.fixture
def terminal_events():
    events: list[str] = []

    def on_finished(source, event):
        events.append("flow_finished")

    def on_failed(source, event):
        events.append("flow_failed")

    with crewai_event_bus.scoped_handlers():
        crewai_event_bus.on(FlowFinishedEvent)(on_finished)
        crewai_event_bus.on(FlowFailedEvent)(on_failed)
        yield events


@pytest.mark.asyncio
async def test_all_racing_or_producers_failing_fails_the_flow(terminal_events):
    handler_runs: list[object] = []
    a_failed = asyncio.Event()

    class BothProducersFail(Flow):
        @start()
        def kick(self):
            return "go"

        @listen(kick)
        async def branch_a(self):
            a_failed.set()
            raise RuntimeError("branch_a failed")

        @listen(kick)
        async def branch_b(self):
            # Fail only after branch_a, so branch_a is the first failure.
            await a_failed.wait()
            raise RuntimeError("branch_b failed")

        @listen(or_(branch_a, branch_b))
        def handler(self, result):
            handler_runs.append(result)

    with pytest.raises(RuntimeError, match="branch_a failed"):
        await BothProducersFail().kickoff_async()
    await asyncio.sleep(0.1)

    assert handler_runs == []
    assert terminal_events == ["flow_failed"]


@pytest.mark.asyncio
async def test_all_three_racing_or_producers_failing_raises_first_failure(
    terminal_events,
):
    b_failed = asyncio.Event()
    a_failed = asyncio.Event()

    class ThreeProducersFail(Flow):
        @start()
        def kick(self):
            return "go"

        @listen(kick)
        async def branch_a(self):
            await b_failed.wait()
            a_failed.set()
            raise ValueError("branch_a failed")

        @listen(kick)
        async def branch_b(self):
            b_failed.set()
            raise RuntimeError("branch_b failed")

        @listen(kick)
        async def branch_c(self):
            await a_failed.wait()
            raise KeyError("branch_c failed")

        @listen(or_(branch_a, branch_b, branch_c))
        def handler(self, result):
            return "handled"

    # branch_b fails first in completion order.
    with pytest.raises(RuntimeError, match="branch_b failed"):
        await ThreeProducersFail().kickoff_async()
    await asyncio.sleep(0.1)

    assert terminal_events == ["flow_failed"]


@pytest.mark.asyncio
async def test_one_successful_racing_or_producer_still_wins(terminal_events):
    a_failed = asyncio.Event()

    class OneProducerFails(Flow):
        @start()
        def kick(self):
            return "go"

        @listen(kick)
        async def branch_a(self):
            a_failed.set()
            raise RuntimeError("branch_a failed")

        @listen(kick)
        async def branch_b(self):
            # Succeed only after branch_a failed, so the race sees the failure first.
            await a_failed.wait()
            return "b-ok"

        @listen(or_(branch_a, branch_b))
        def handler(self, result):
            return f"handled:{result}"

    result = await OneProducerFails().kickoff_async()
    await asyncio.sleep(0.1)

    assert result == "handled:b-ok"
    assert terminal_events == ["flow_finished"]


@pytest.mark.asyncio
async def test_racing_or_producers_succeeding_keeps_first_wins(terminal_events):
    handled: list[object] = []

    class BothProducersSucceed(Flow):
        @start()
        def kick(self):
            return "go"

        @listen(kick)
        async def branch_a(self):
            return "a"

        @listen(kick)
        async def branch_b(self):
            await asyncio.sleep(0.05)
            return "b"

        @listen(or_(branch_a, branch_b))
        def handler(self, result):
            handled.append(result)
            return f"handled:{result}"

    result = await BothProducersSucceed().kickoff_async()
    await asyncio.sleep(0.1)

    assert handled == ["a"]
    assert result == "handled:a"
    assert terminal_events == ["flow_finished"]
