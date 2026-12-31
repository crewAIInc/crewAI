"""Regression tests for #11775: a method re-running must not re-arm or_() listeners elsewhere.

The issue's two scripts are reproduced here with asyncio.Event barriers instead of
sleeps so the ordering (the loop or router re-runs between the two inputs of the
unrelated or_() listener) is deterministic.
"""

import asyncio

from crewai.flow.flow import Flow, listen, or_, router, start


def test_loop_elsewhere_does_not_rearm_unrelated_or_listener():
    """A preview loop repeats while the two research results are still in flight."""
    runs: list[str] = []
    share_ran = asyncio.Event()
    loop_done = asyncio.Event()

    class AgendaFlow(Flow):
        @start()
        async def research_a(self):
            return "a"

        @start()
        async def research_b(self):
            await loop_done.wait()
            return "b"

        @listen(or_(research_a, research_b))
        def share_first_findings(self):
            runs.append("share")
            share_ran.set()

        @start()
        async def draft_agenda(self):
            await share_ran.wait()
            return "draft"

        @router(or_(draft_agenda, "revise"))
        async def review(self):
            n = self.state["reviews"] = self.state.get("reviews", 0) + 1
            if n < 2:
                return "revise"
            loop_done.set()
            return "approved"

    flow = AgendaFlow()
    asyncio.run(flow.kickoff_async())

    assert flow.state["reviews"] == 2
    assert runs == ["share"]


def test_router_rerun_does_not_rearm_unrelated_or_listener():
    """A router runs once for each of two inputs while the research results are in flight."""
    runs: list[str] = []
    share_ran = asyncio.Event()
    router_done = asyncio.Event()

    class PrepFlow(Flow):
        @start()
        async def research_a(self):
            return "a"

        @start()
        async def research_b(self):
            await router_done.wait()
            return "b"

        @listen(or_(research_a, research_b))
        def share_first_findings(self):
            runs.append("share")
            share_ran.set()

        @start()
        async def fetch_calendar(self):
            return "calendar"

        @start()
        async def fetch_crm(self):
            await share_ran.wait()
            return "crm"

        @router(or_(fetch_calendar, fetch_crm))
        def check_inputs(self):
            n = self.state["inputs"] = self.state.get("inputs", 0) + 1
            if n == 2:
                router_done.set()
            return "checked"

    flow = PrepFlow()
    asyncio.run(flow.kickoff_async())

    assert flow.state["inputs"] == 2
    assert runs == ["share"]


def test_or_listener_fires_once_no_matching_cycle():
    """Guard: when nothing re-runs, the or_() listener still runs once (no under-firing)."""
    runs: list[str] = []

    class PrepFlow(Flow):
        @start()
        async def research_a(self):
            return "a"

        @start()
        async def research_b(self):
            await asyncio.sleep(0.05)
            return "b"

        @listen(or_(research_a, research_b))
        def share_first_findings(self):
            runs.append("share")

    asyncio.run(PrepFlow().kickoff_async())
    assert runs == ["share"]
