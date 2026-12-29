"""A failing or_() handler must fail the flow when its producers race (#11675)."""

from __future__ import annotations

import asyncio

import pytest

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.flow_events import FlowFailedEvent, FlowFinishedEvent
from crewai.flow.flow import Flow, listen, or_, start


class RacingOrHandlerFlow(Flow):
    def __init__(self) -> None:
        super().__init__()
        self.handler_attempted = asyncio.Event()
        self.handler_calls: list[str] = []

    @start()
    def kick(self) -> str:
        return "go"

    @listen(kick)
    async def branch_a(self) -> str:
        return "a-ok"

    @listen(kick)
    async def branch_b(self) -> str:
        # Finish only after branch_a won and its handler already raised, so
        # branch_b deterministically becomes the next completed producer.
        await self.handler_attempted.wait()
        return "b-ok"

    @listen(or_(branch_a, branch_b))
    def handler(self, result: str) -> None:
        self.handler_calls.append(str(result))
        self.handler_attempted.set()
        raise RuntimeError("handler failed")


class RacingProducerFailureFlow(Flow):
    def __init__(self) -> None:
        super().__init__()
        self.failed = asyncio.Event()

    @start()
    def kick(self) -> str:
        return "go"

    @listen(kick)
    async def branch_a(self) -> str:
        self.failed.set()
        raise RuntimeError("producer failed")

    @listen(kick)
    async def branch_b(self) -> str:
        await self.failed.wait()
        return "b-ok"

    @listen(or_(branch_a, branch_b))
    def handler(self, result: str) -> str:
        return f"handled {result}"


@pytest.mark.asyncio
async def test_racing_or_handler_failure_fails_the_flow() -> None:
    terminal: list[str] = []
    flow = RacingOrHandlerFlow()

    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(FlowFinishedEvent)
        def on_finished(source, event) -> None:
            terminal.append("flow_finished")

        @crewai_event_bus.on(FlowFailedEvent)
        def on_failed(source, event) -> None:
            terminal.append("flow_failed")

        with pytest.raises(RuntimeError, match="handler failed"):
            await flow.kickoff_async()
        await asyncio.sleep(0.1)

    assert terminal == ["flow_failed"]
    assert flow.handler_calls == ["a-ok"]


@pytest.mark.asyncio
async def test_failing_racing_producer_still_lets_another_win() -> None:
    flow = RacingProducerFailureFlow()

    result = await flow.kickoff_async()

    assert result == "handled b-ok"
