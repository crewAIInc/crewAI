"""Regression tests for #11775: a method re-running must not re-arm or_() listeners elsewhere.

The issue's two scripts are reproduced here with asyncio.Event barriers instead of
sleeps so the ordering (the loop or router re-runs between the two inputs of the
unrelated or_() listener) is deterministic.
"""

import asyncio

from crewai.flow.flow import Flow, and_, listen, or_, router, start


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


def test_rearm_stops_at_an_and_gate():
    """An and_() gate also needs its other events, so the walk stops there.

    The or_() listener downstream of the gate is only reachable through a
    listener that may not run in the new cycle, so it stays fired.
    """

    class GateFlow(Flow):
        @start()
        def begin(self):
            return "begin"

        @router(or_(begin, "again"))
        def loop(self):
            return "again"

        @listen(and_(loop, "never_happens"))
        def gate(self):
            return "gate"

        @listen(or_(gate, begin))
        def merge(self):
            return "merge"

    flow = GateFlow()
    flow._fired_or_listeners.add("merge")

    flow._rearm_downstream_or_listeners("loop")

    assert "merge" in flow._fired_or_listeners


def test_rearm_passes_through_a_listener_the_trigger_runs():
    """The same chain without the and_() gate still re-arms what listens past it."""

    class ChainFlow(Flow):
        @start()
        def begin(self):
            return "begin"

        @listen(begin)
        def loop(self):
            return "loop"

        @listen(loop)
        def gate(self):
            return "gate"

        @listen(or_(gate, begin))
        def merge(self):
            return "merge"

    flow = ChainFlow()
    flow._fired_or_listeners.add("merge")

    flow._rearm_downstream_or_listeners("loop")

    assert "merge" not in flow._fired_or_listeners


def test_rearm_follows_a_declared_human_feedback_outcome():
    """A method that declares feedback outcomes emits them, so what listens on
    one of them is downstream and gets re-armed."""
    from crewai.flow import human_feedback

    class AnswerFlow(Flow):
        @start()
        def begin(self):
            return "begin"

        @listen(begin)
        @human_feedback(message="Approve?", emit=["approved", "rejected"])
        def ask(self):
            return "ask"

        @listen(or_("approved", "rejected"))
        def after_any_answer(self):
            return "after"

    flow = AnswerFlow()
    flow._fired_or_listeners.add("after_any_answer")

    flow._rearm_downstream_or_listeners("ask")

    assert "after_any_answer" not in flow._fired_or_listeners


def test_rearm_keeps_or_listener_when_trigger_alone_does_not_satisfy_it():
    """An or_(and_(a, b), c) listener is not re-armed when only a fires: the
    trigger alone does not satisfy its condition, so it stays fired."""

    class OrAndFlow(Flow):
        @start()
        def a(self):
            return "a"

        @start()
        def b(self):
            return "b"

        @start()
        def c(self):
            return "c"

        @listen(or_(and_(a, b), c))
        def merge(self):
            return "merge"

    flow = OrAndFlow()
    flow._fired_or_listeners.add("merge")

    flow._rearm_downstream_or_listeners("a")
    assert "merge" in flow._fired_or_listeners

    flow._rearm_downstream_or_listeners("c")
    assert "merge" not in flow._fired_or_listeners
