"""Test Flow creation and execution basic functionality."""

import asyncio
import threading
from datetime import datetime
from typing import Optional

import pytest
from pydantic import BaseModel

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.flow_events import (
    FlowFinishedEvent,
    FlowPlotEvent,
    FlowStartedEvent,
    MethodExecutionFinishedEvent,
    MethodExecutionStartedEvent,
)
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.flow.flow_definition import FlowDefinition


def test_simple_sequential_flow():
    """Test a simple flow with two steps called sequentially."""
    execution_order = []

    class SimpleFlow(Flow):
        @start()
        def step_1(self):
            execution_order.append("step_1")

        @listen(step_1)
        def step_2(self):
            execution_order.append("step_2")

    flow = SimpleFlow()
    flow.kickoff()

    assert execution_order == ["step_1", "step_2"]


def test_flow_with_multiple_starts():
    """Test a flow with multiple start methods."""
    execution_order = []

    class MultiStartFlow(Flow):
        @start()
        def step_a(self):
            execution_order.append("step_a")

        @start()
        def step_b(self):
            execution_order.append("step_b")

        @listen(step_a)
        def step_c(self):
            execution_order.append("step_c")

        @listen(step_b)
        def step_d(self):
            execution_order.append("step_d")

    flow = MultiStartFlow()
    flow.kickoff()

    assert "step_a" in execution_order
    assert "step_b" in execution_order
    assert "step_c" in execution_order
    assert "step_d" in execution_order
    assert execution_order.index("step_c") > execution_order.index("step_a")
    assert execution_order.index("step_d") > execution_order.index("step_b")


def test_cyclic_flow():
    """Test a cyclic flow that runs a finite number of iterations."""
    execution_order = []

    class CyclicFlow(Flow):
        iteration = 0
        max_iterations = 3

        @start("loop")
        def step_1(self):
            if self.iteration >= self.max_iterations:
                return  # Do not proceed further
            execution_order.append(f"step_1_{self.iteration}")

        @listen(step_1)
        def step_2(self):
            execution_order.append(f"step_2_{self.iteration}")

        @router(step_2)
        def step_3(self):
            execution_order.append(f"step_3_{self.iteration}")
            self.iteration += 1
            if self.iteration < self.max_iterations:
                return "loop"

            return "exit"

    flow = CyclicFlow()
    flow.kickoff()

    expected_order = []
    for i in range(flow.max_iterations):
        expected_order.extend([f"step_1_{i}", f"step_2_{i}", f"step_3_{i}"])

    assert execution_order == expected_order


def test_flow_with_and_condition():
    """Test a flow where a step waits for multiple other steps to complete."""
    execution_order = []

    class AndConditionFlow(Flow):
        @start()
        def step_1(self):
            execution_order.append("step_1")

        @start()
        def step_2(self):
            execution_order.append("step_2")

        @listen(and_(step_1, step_2))
        def step_3(self):
            execution_order.append("step_3")

    flow = AndConditionFlow()
    flow.kickoff()

    assert "step_1" in execution_order
    assert "step_2" in execution_order
    assert execution_order[-1] == "step_3"
    assert execution_order.index("step_3") > execution_order.index("step_1")
    assert execution_order.index("step_3") > execution_order.index("step_2")


def test_flow_with_or_condition():
    """Test a flow where a step is triggered when any of multiple steps complete."""
    execution_order = []

    class OrConditionFlow(Flow):
        @start()
        def step_a(self):
            execution_order.append("step_a")

        @start()
        def step_b(self):
            execution_order.append("step_b")

        @listen(or_(step_a, step_b))
        def step_c(self):
            execution_order.append("step_c")

    flow = OrConditionFlow()
    flow.kickoff()

    assert "step_a" in execution_order or "step_b" in execution_order
    assert "step_c" in execution_order
    assert execution_order.index("step_c") > min(
        execution_order.index("step_a"), execution_order.index("step_b")
    )


def test_flow_executes_and_condition_with_single_branch_or():
    class NestedConditionFlow(Flow):
        @start()
        def event_a(self):
            return "a"

        @listen(event_a)
        def event_b(self):
            return "b"

        @router(event_b)
        def emit_event_c(self):
            return "event_c"

        @listen(and_(event_a, event_b, or_("event_c")))
        def event_d(self):
            return "done"

    assert NestedConditionFlow().kickoff() == "done"


def test_or_listener_fires_once_across_parallel_starts():
    """Parallel ``@start`` paths feeding ``or_`` must not double-fire the listener."""
    fire_count = 0

    class ParallelOrFlow(Flow):
        @start()
        async def fast_start(self):
            return "fast"

        @start()
        async def slow_start(self):
            await asyncio.sleep(0.2)
            return "slow"

        @listen(or_(fast_start, slow_start))
        def handler(self):
            nonlocal fire_count
            fire_count += 1

    asyncio.run(ParallelOrFlow().kickoff_async())

    assert fire_count == 1


def test_or_listener_re_arms_across_router_loop():
    """Regression for #5972: multi-source ``or_`` re-fires on each router emission."""
    fire_count = 0

    class CyclicOrFlow(Flow):
        iteration = 0

        @start()
        def kick(self):
            return "kick"

        @router(kick)
        def initial_router(self):
            return "SignalA"

        @listen(or_("SignalA", "SignalB"))
        def handler(self):
            nonlocal fire_count
            fire_count += 1

        @router(handler)
        def loop_router(self):
            self.iteration += 1
            return "stop" if self.iteration >= 3 else "SignalB"

    CyclicOrFlow().kickoff()

    assert fire_count == 3


def test_or_listener_does_not_double_fire_across_chained_routers():
    """Chained routers within one dispatch wave must not re-fire the same ``or_`` listener."""
    fire_count = 0

    class ChainedRouterOrFlow(Flow):
        @start()
        def kick(self):
            return "kick"

        @router(kick)
        def router_a(self):
            return "SignalA"

        @router("SignalA")
        def router_b(self):
            return "SignalB"

        @listen(or_("SignalA", "SignalB"))
        def handler(self):
            nonlocal fire_count
            fire_count += 1

    ChainedRouterOrFlow().kickoff()

    assert fire_count == 1


def test_flow_with_router():
    """Test a flow that uses a router method to determine the next step."""
    execution_order = []

    class RouterFlow(Flow):
        @start()
        def start_method(self):
            execution_order.append("start_method")

        @router(start_method)
        def router(self):
            execution_order.append("router")
            # Ensure the condition is set to True to follow the "step_if_true" path
            condition = True
            return "step_if_true" if condition else "step_if_false"

        @listen("step_if_true")
        def truthy(self):
            execution_order.append("step_if_true")

        @listen("step_if_false")
        def falsy(self):
            execution_order.append("step_if_false")

    flow = RouterFlow()
    flow.kickoff()

    assert execution_order == ["start_method", "router", "step_if_true"]


def test_start_runtime_uses_flow_definition_without_legacy_start_metadata():
    execution_order = []

    class DefinitionStartFlow(Flow):
        @start()
        def begin(self):
            execution_order.append("begin")
            return "begin"

        @router(begin)
        def route(self):
            execution_order.append("route")
            return "branch_event"

        @start("branch_event")
        def branch(self):
            execution_order.append("branch")
            return "branch"

        @listen(branch)
        def done(self):
            execution_order.append("done")

    assert not hasattr(DefinitionStartFlow.__dict__["begin"], "__is_start_method__")
    assert not hasattr(DefinitionStartFlow.__dict__["branch"], "__trigger_methods__")

    DefinitionStartFlow().kickoff()

    assert execution_order == ["begin", "route", "branch", "done"]


def test_listen_runtime_uses_flow_definition_without_legacy_listener_metadata():
    execution_order = []

    class DefinitionListenFlow(Flow):
        @start()
        def begin(self):
            execution_order.append("begin")

        @listen(begin)
        def by_callable(self):
            execution_order.append("by_callable")

        @listen(and_(begin, by_callable))
        def by_and(self):
            execution_order.append("by_and")

        @listen(or_(and_(begin, by_callable), "fallback"))
        def nested(self):
            execution_order.append("nested")

    for method_name in ("by_callable", "by_and", "nested"):
        method = DefinitionListenFlow.__dict__[method_name]
        assert not hasattr(method, "__trigger_methods__")
        assert not hasattr(method, "__condition_type__")
        assert not hasattr(method, "__trigger_condition__")

    DefinitionListenFlow().kickoff()

    assert execution_order[0] == "begin"
    assert {"by_callable", "by_and", "nested"}.issubset(execution_order)


def test_router_runtime_uses_flow_definition_without_legacy_router_metadata():
    execution_order = []

    class DefinitionRouterFlow(Flow):
        @start()
        def begin(self):
            execution_order.append("begin")
            return "begin"

        @router(begin, emit=["go_left"])
        def decide(self):
            execution_order.append("decide")
            return "go_left"

        @listen("go_left")
        def handle_left(self):
            execution_order.append("handle_left")

    route = DefinitionRouterFlow.__dict__["decide"]
    assert not hasattr(route, "__is_router__")
    assert not hasattr(route, "__router_emit__")
    assert not hasattr(route, "__trigger_methods__")
    assert not hasattr(route, "__condition_type__")
    assert not hasattr(route, "__trigger_condition__")

    DefinitionRouterFlow().kickoff()

    assert execution_order == ["begin", "decide", "handle_left"]


def test_start_router_runtime_routes_public_dsl_return_value():
    execution_order = []

    class StartRouterFlow(Flow):
        @start()
        @router(emit=["continue"])
        def decide(self):
            execution_order.append("decide")
            return "continue"

        @listen("continue")
        def handle_continue(self, result):
            execution_order.append(f"handle_continue:{result}")
            return "done"

    assert StartRouterFlow().kickoff() == "done"
    assert execution_order == ["decide", "handle_continue:continue"]


def test_start_router_runtime_chains_to_stacked_listener_router():
    execution_order = []

    class ChainedStartRouterFlow(Flow):
        @start()
        @router(emit=["approved", "not_approved"])
        def first_router(self):
            execution_order.append("first_router")
            return "approved"

        @listen("approved")
        @router(emit=["second_approval", "not_approved"])
        def second_router(self):
            execution_order.append("second_router")
            return "second_approval"

        @listen("second_approval")
        def handle_second_approval(self, result):
            execution_order.append(f"handle_second_approval:{result}")
            return "done"

    assert ChainedStartRouterFlow().kickoff() == "done"
    assert execution_order == [
        "first_router",
        "second_router",
        "handle_second_approval:second_approval",
    ]


def test_router_falsy_result_emits_runtime_event():
    execution_order = []

    class FalsyRouterResultFlow(Flow):
        @start()
        def begin(self):
            execution_order.append("begin")

        @router(begin)
        def decide(self):
            execution_order.append("decide")
            return 0

        @listen("0")
        def handle_zero(self):
            execution_order.append("handle_zero")

    FalsyRouterResultFlow().kickoff()

    assert execution_order == ["begin", "decide", "handle_zero"]


def test_async_flow():
    """Test an asynchronous flow."""
    execution_order = []

    class AsyncFlow(Flow):
        @start()
        async def step_1(self):
            execution_order.append("step_1")
            await asyncio.sleep(0.1)

        @listen(step_1)
        async def step_2(self):
            execution_order.append("step_2")
            await asyncio.sleep(0.1)

    flow = AsyncFlow()
    asyncio.run(flow.kickoff_async())

    assert execution_order == ["step_1", "step_2"]


def test_flow_with_exceptions():
    """Test flow behavior when exceptions occur in steps."""
    execution_order = []

    class ExceptionFlow(Flow):
        @start()
        def step_1(self):
            execution_order.append("step_1")
            raise ValueError("An error occurred in step_1")

        @listen(step_1)
        def step_2(self):
            execution_order.append("step_2")

    flow = ExceptionFlow()

    with pytest.raises(ValueError):
        flow.kickoff()

    # Ensure step_2 did not execute
    assert execution_order == ["step_1"]


def test_flow_restart():
    """Test restarting a flow after it has completed."""
    execution_order = []

    class RestartableFlow(Flow):
        @start()
        def step_1(self):
            execution_order.append("step_1")

        @listen(step_1)
        def step_2(self):
            execution_order.append("step_2")

    flow = RestartableFlow()
    flow.kickoff()
    flow.kickoff()

    assert execution_order == ["step_1", "step_2", "step_1", "step_2"]


def test_flow_with_custom_state():
    """Test a flow that maintains and modifies internal state."""

    class StateFlow(Flow):
        def __init__(self):
            super().__init__()
            self.counter = 0

        @start()
        def step_1(self):
            self.counter += 1

        @listen(step_1)
        def step_2(self):
            self.counter *= 2
            assert self.counter == 2

    flow = StateFlow()
    flow.kickoff()
    assert flow.counter == 2


def test_flow_uuid_unstructured():
    """Test that unstructured (dictionary) flow states automatically get a UUID that persists."""
    initial_id = None

    class UUIDUnstructuredFlow(Flow):
        @start()
        def first_method(self):
            nonlocal initial_id
            assert "id" in self.state
            assert isinstance(self.state["id"], str)
            initial_id = self.state["id"]
            self.state["data"] = "example"

        @listen(first_method)
        def second_method(self):
            # Ensure the ID persists after state updates
            assert "id" in self.state
            assert self.state["id"] == initial_id
            self.state["more_data"] = "test"
            assert self.state["id"] == initial_id

    flow = UUIDUnstructuredFlow()
    flow.kickoff()
    assert flow.state["id"] == initial_id
    assert len(flow.state["id"]) == 36


def test_flow_uuid_structured():
    """Test that structured (Pydantic) flow states automatically get a UUID that persists."""
    initial_id = None

    class MyStructuredState(BaseModel):
        counter: int = 0
        message: str = "initial"

    class UUIDStructuredFlow(Flow[MyStructuredState]):
        @start()
        def first_method(self):
            nonlocal initial_id
            assert hasattr(self.state, "id")
            assert isinstance(self.state.id, str)
            initial_id = self.state.id
            self.state.counter += 1
            self.state.message = "updated"

        @listen(first_method)
        def second_method(self):
            # Ensure the ID persists after state updates
            assert hasattr(self.state, "id")
            assert self.state.id == initial_id
            self.state.counter += 1
            self.state.message = "final"
            assert self.state.id == initial_id

    flow = UUIDStructuredFlow()
    flow.kickoff()
    assert flow.state.id == initial_id
    assert len(flow.state.id) == 36
    assert flow.state.counter == 2
    assert flow.state.message == "final"


def test_router_with_multiple_conditions():
    """Test a router that triggers when any of multiple steps complete (OR condition),
    and another router that triggers only after all specified steps complete (AND condition).
    """

    execution_order = []

    class ComplexRouterFlow(Flow):
        @start()
        def step_a(self):
            execution_order.append("step_a")

        @start()
        def step_b(self):
            execution_order.append("step_b")

        @router(or_("step_a", "step_b"))
        def router_or(self):
            execution_order.append("router_or")
            return "next_step_or"

        @listen("next_step_or")
        def handle_next_step_or_event(self):
            execution_order.append("handle_next_step_or_event")

        @listen(handle_next_step_or_event)
        def branch_2_step(self):
            execution_order.append("branch_2_step")

        @router(and_(handle_next_step_or_event, branch_2_step))
        def router_and(self):
            execution_order.append("router_and")
            return "final_step"

        @listen("final_step")
        def log_final_step(self):
            execution_order.append("log_final_step")

    flow = ComplexRouterFlow()
    flow.kickoff()

    assert "step_a" in execution_order
    assert "step_b" in execution_order
    assert "router_or" in execution_order
    assert "handle_next_step_or_event" in execution_order
    assert "branch_2_step" in execution_order
    assert "router_and" in execution_order
    assert "log_final_step" in execution_order

    assert execution_order.index("router_and") > execution_order.index(
        "handle_next_step_or_event"
    )
    assert execution_order.index("router_and") > execution_order.index("branch_2_step")

    # final_step should run after router_and
    assert execution_order.index("log_final_step") > execution_order.index("router_and")


def test_unstructured_flow_event_emission():
    """Test that the correct events are emitted during unstructured flow
    execution with all fields validated."""

    class PoemFlow(Flow):
        @start()
        def prepare_flower(self):
            self.state["flower"] = "roses"
            return "foo"

        @start()
        def prepare_color(self):
            self.state["color"] = "red"
            return "bar"

        @listen(prepare_color)
        def write_first_sentence(self):
            return f"{self.state['flower']} are {self.state['color']}"

        @listen(write_first_sentence)
        def finish_poem(self, first_sentence):
            separator = self.state.get("separator", "\n")
            return separator.join([first_sentence, "violets are blue"])

        @listen(finish_poem)
        def save_poem_to_database(self):
            return "roses are red\nviolets are blue"

    flow = PoemFlow()
    received_events = []
    lock = threading.Lock()
    all_events_received = threading.Event()
    expected_event_count = (
        7  # 1 FlowStarted + 5 MethodExecutionStarted + 1 FlowFinished
    )

    @crewai_event_bus.on(FlowStartedEvent)
    def handle_flow_start(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(MethodExecutionStartedEvent)
    def handle_method_start(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(FlowFinishedEvent)
    def handle_flow_end(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    flow.kickoff(inputs={"separator": ", "})

    assert all_events_received.wait(timeout=5), "Timeout waiting for all flow events"

    # (async handlers may append out of order)
    with lock:
        received_events.sort(key=lambda e: e.timestamp)

    assert isinstance(received_events[0], FlowStartedEvent)
    assert received_events[0].flow_name == "PoemFlow"
    assert received_events[0].inputs == {"separator": ", "}
    assert isinstance(received_events[0].timestamp, datetime)

    for event in received_events[1:-1]:
        assert isinstance(event, MethodExecutionStartedEvent)
        assert event.flow_name == "PoemFlow"
        assert isinstance(event.state, dict)
        assert isinstance(event.state["id"], str)
        assert event.state["separator"] == ", "

    assert received_events[1].method_name == "prepare_flower"
    assert received_events[1].params == {}
    assert "flower" not in received_events[1].state

    assert received_events[2].method_name == "prepare_color"
    assert received_events[2].params == {}
    print("received_events[2]", received_events[2])
    assert "flower" in received_events[2].state

    assert received_events[3].method_name == "write_first_sentence"
    assert received_events[3].params == {}
    assert received_events[3].state["flower"] == "roses"
    assert received_events[3].state["color"] == "red"

    assert received_events[4].method_name == "finish_poem"
    assert received_events[4].params == {"_0": "roses are red"}
    assert received_events[4].state["flower"] == "roses"
    assert received_events[4].state["color"] == "red"

    assert received_events[5].method_name == "save_poem_to_database"
    assert received_events[5].params == {}
    assert received_events[5].state["flower"] == "roses"
    assert received_events[5].state["color"] == "red"

    assert isinstance(received_events[6], FlowFinishedEvent)
    assert received_events[6].flow_name == "PoemFlow"
    assert received_events[6].result == "roses are red\nviolets are blue"
    assert isinstance(received_events[6].timestamp, datetime)


def test_flow_trigger_payload_injection():
    captured_payload = []

    class TriggerFlow(Flow):
        @start()
        def start_method(self, crewai_trigger_payload=None):
            captured_payload.append(crewai_trigger_payload)
            return "started"

        @listen(start_method)
        def second_method(self):
            captured_payload.append("no_parameter")
            return "finished"

    flow = TriggerFlow()

    test_payload = "This is important trigger data"
    flow.kickoff(inputs={"crewai_trigger_payload": test_payload})

    assert captured_payload == [test_payload, "no_parameter"]


def test_flow_trigger_payload_injection_multiple_starts():
    captured_payloads = []

    class MultiStartFlow(Flow):
        @start()
        def start_method_1(self, crewai_trigger_payload=None):
            captured_payloads.append(("start_1", crewai_trigger_payload))
            return "start_1_done"

        @start()
        def start_method_2(self, crewai_trigger_payload=None):
            captured_payloads.append(("start_2", crewai_trigger_payload))
            return "start_2_done"

    flow = MultiStartFlow()

    test_payload = "Multiple start trigger data"
    flow.kickoff(inputs={"crewai_trigger_payload": test_payload})

    assert captured_payloads == [("start_1", test_payload), ("start_2", test_payload)]


def test_flow_without_trigger_payload():
    captured_payload = []

    class NormalFlow(Flow):
        @start()
        def start_method(self, crewai_trigger_payload=None):
            captured_payload.append(crewai_trigger_payload)
            return "no_trigger"

    flow = NormalFlow()

    flow.kickoff(inputs={"other_data": "some value"})

    assert captured_payload[0] is None


def test_flow_trigger_payload_with_structured_state():
    class TriggerState(BaseModel):
        id: str = "test"
        message: str = ""

    class StructuredFlow(Flow[TriggerState]):
        @start()
        def start_method(self, crewai_trigger_payload=None):
            return crewai_trigger_payload

    flow = StructuredFlow()

    test_payload = "Structured state trigger data"
    result = flow.kickoff(inputs={"crewai_trigger_payload": test_payload})

    assert result == test_payload


def test_flow_start_method_without_trigger_parameter():
    execution_order = []

    class FlowWithoutParameter(Flow):
        @start()
        def start_without_param(self):
            execution_order.append("start_executed")
            return "started"

        @listen(start_without_param)
        def second_method(self):
            execution_order.append("second_executed")
            return "finished"

    flow = FlowWithoutParameter()

    result = flow.kickoff(inputs={"crewai_trigger_payload": "some data"})

    assert execution_order == ["start_executed", "second_executed"]
    assert result == "finished"


def test_async_flow_with_trigger_payload():
    captured_payload = []

    class AsyncTriggerFlow(Flow):
        @start()
        async def async_start_method(self, crewai_trigger_payload=None):
            captured_payload.append(crewai_trigger_payload)
            await asyncio.sleep(0.01)
            return "async_started"

        @listen(async_start_method)
        async def async_second_method(self, result):
            captured_payload.append(result)
            await asyncio.sleep(0.01)
            return "async_finished"

    flow = AsyncTriggerFlow()

    test_payload = "Async trigger data"
    result = asyncio.run(
        flow.kickoff_async(inputs={"crewai_trigger_payload": test_payload})
    )

    assert captured_payload == [test_payload, "async_started"]
    assert result == "async_finished"


def test_structured_flow_event_emission():
    """Test that the correct events are emitted during structured flow
    execution with all fields validated."""

    class OnboardingState(BaseModel):
        name: str = ""
        sent: bool = False

    class OnboardingFlow(Flow[OnboardingState]):
        @start()
        def user_signs_up(self):
            self.state.sent = False

        @listen(user_signs_up)
        def send_welcome_message(self):
            self.state.sent = True
            return f"Welcome, {self.state.name}!"

    flow = OnboardingFlow()

    received_events = []
    lock = threading.Lock()
    all_events_received = threading.Event()
    expected_event_count = 6  # 1 FlowStarted + 2 MethodExecutionStarted + 2 MethodExecutionFinished + 1 FlowFinished

    @crewai_event_bus.on(FlowStartedEvent)
    def handle_flow_start(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(MethodExecutionStartedEvent)
    def handle_method_start(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(MethodExecutionFinishedEvent)
    def handle_method_end(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(FlowFinishedEvent)
    def handle_flow_end(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    flow.kickoff(inputs={"name": "Anakin"})

    assert all_events_received.wait(timeout=5), "Timeout waiting for all flow events"

    with lock:
        received_events.sort(key=lambda e: e.timestamp)

    assert isinstance(received_events[0], FlowStartedEvent)
    assert received_events[0].flow_name == "OnboardingFlow"
    assert received_events[0].inputs == {"name": "Anakin"}
    assert isinstance(received_events[0].timestamp, datetime)

    assert isinstance(received_events[1], MethodExecutionStartedEvent)
    assert received_events[1].method_name == "user_signs_up"

    assert isinstance(received_events[2], MethodExecutionFinishedEvent)
    assert received_events[2].method_name == "user_signs_up"

    assert isinstance(received_events[3], MethodExecutionStartedEvent)
    assert received_events[3].method_name == "send_welcome_message"
    assert received_events[3].params == {}
    assert received_events[3].state["sent"] is False

    assert isinstance(received_events[4], MethodExecutionFinishedEvent)
    assert received_events[4].method_name == "send_welcome_message"
    assert received_events[4].state["sent"] is True
    assert received_events[4].result == "Welcome, Anakin!"

    assert isinstance(received_events[5], FlowFinishedEvent)
    assert received_events[5].flow_name == "OnboardingFlow"
    assert received_events[5].result == "Welcome, Anakin!"
    assert isinstance(received_events[5].timestamp, datetime)


def test_stateless_flow_event_emission():
    """Test that the correct events are emitted stateless during flow execution
    with all fields validated."""

    class StatelessFlow(Flow):
        @start()
        def init(self):
            pass

        @listen(init)
        def process(self):
            return "Deeds will not be less valiant because they are unpraised."

    event_log = []

    def handle_event(_, event):
        event_log.append(event)

    flow = StatelessFlow()
    received_events = []
    lock = threading.Lock()
    all_events_received = threading.Event()
    expected_event_count = 6  # 1 FlowStarted + 2 MethodExecutionStarted + 2 MethodExecutionFinished + 1 FlowFinished

    @crewai_event_bus.on(FlowStartedEvent)
    def handle_flow_start(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(MethodExecutionStartedEvent)
    def handle_method_start(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(MethodExecutionFinishedEvent)
    def handle_method_end(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    @crewai_event_bus.on(FlowFinishedEvent)
    def handle_flow_end(source, event):
        with lock:
            received_events.append(event)
            if len(received_events) == expected_event_count:
                all_events_received.set()

    flow.kickoff()

    assert all_events_received.wait(timeout=5), "Timeout waiting for all flow events"

    with lock:
        received_events.sort(key=lambda e: e.timestamp)

    assert isinstance(received_events[0], FlowStartedEvent)
    assert received_events[0].flow_name == "StatelessFlow"
    assert received_events[0].inputs is None
    assert isinstance(received_events[0].timestamp, datetime)

    assert isinstance(received_events[1], MethodExecutionStartedEvent)
    assert received_events[1].method_name == "init"

    assert isinstance(received_events[2], MethodExecutionFinishedEvent)
    assert received_events[2].method_name == "init"

    assert isinstance(received_events[3], MethodExecutionStartedEvent)
    assert received_events[3].method_name == "process"

    assert isinstance(received_events[4], MethodExecutionFinishedEvent)
    assert received_events[4].method_name == "process"

    assert isinstance(received_events[5], FlowFinishedEvent)
    assert received_events[5].flow_name == "StatelessFlow"
    assert (
        received_events[5].result
        == "Deeds will not be less valiant because they are unpraised."
    )
    assert isinstance(received_events[5].timestamp, datetime)


def test_flow_plotting():
    class StatelessFlow(Flow):
        @start()
        def init(self):
            return "Initializing flow..."

        @listen(init)
        def process(self):
            return "Deeds will not be less valiant because they are unpraised."

    flow = StatelessFlow()
    flow.kickoff()
    received_events = []
    event_received = threading.Event()

    @crewai_event_bus.on(FlowPlotEvent)
    def handle_flow_plot(source, event):
        received_events.append(event)
        event_received.set()

    flow.plot("test_flow", show=False)

    assert event_received.wait(timeout=5), "Timeout waiting for plot event"
    assert len(received_events) == 1
    assert isinstance(received_events[0], FlowPlotEvent)
    assert received_events[0].flow_name == "StatelessFlow"
    assert isinstance(received_events[0].timestamp, datetime)


def test_multiple_routers_from_same_trigger():
    """Test that multiple routers triggered by the same method all activate their listeners."""
    execution_order = []

    class MultiRouterFlow(Flow):
        def __init__(self):
            super().__init__()
            # Set diagnosed conditions to trigger all routers
            self.state["diagnosed_conditions"] = "DHA"  # Contains D, H, and A

        @start()
        def scan_medical(self):
            execution_order.append("scan_medical")
            return "scan_complete"

        @router(scan_medical)
        def diagnose_conditions(self):
            execution_order.append("diagnose_conditions")
            return "diagnosis_complete"

        @router(diagnose_conditions)
        def diabetes_router(self):
            execution_order.append("diabetes_router")
            if "D" in self.state["diagnosed_conditions"]:
                return "diabetes"
            return None

        @listen("diabetes")
        def diabetes_analysis(self):
            execution_order.append("diabetes_analysis")
            return "diabetes_analysis_complete"

        @router(diagnose_conditions)
        def hypertension_router(self):
            execution_order.append("hypertension_router")
            if "H" in self.state["diagnosed_conditions"]:
                return "hypertension"
            return None

        @listen("hypertension")
        def hypertension_analysis(self):
            execution_order.append("hypertension_analysis")
            return "hypertension_analysis_complete"

        @router(diagnose_conditions)
        def anemia_router(self):
            execution_order.append("anemia_router")
            if "A" in self.state["diagnosed_conditions"]:
                return "anemia"
            return None

        @listen("anemia")
        def anemia_analysis(self):
            execution_order.append("anemia_analysis")
            return "anemia_analysis_complete"

    flow = MultiRouterFlow()
    flow.kickoff()

    assert "scan_medical" in execution_order
    assert "diagnose_conditions" in execution_order

    assert "diabetes_router" in execution_order
    assert "hypertension_router" in execution_order
    assert "anemia_router" in execution_order

    # Verify all listeners were called - this is the key test for the fix
    assert "diabetes_analysis" in execution_order
    assert "hypertension_analysis" in execution_order
    assert "anemia_analysis" in execution_order

    assert execution_order.index("diagnose_conditions") > execution_order.index(
        "scan_medical"
    )

    assert execution_order.index("diabetes_router") > execution_order.index(
        "diagnose_conditions"
    )
    assert execution_order.index("hypertension_router") > execution_order.index(
        "diagnose_conditions"
    )
    assert execution_order.index("anemia_router") > execution_order.index(
        "diagnose_conditions"
    )

    assert execution_order.index("diabetes_analysis") > execution_order.index(
        "diabetes_router"
    )
    assert execution_order.index("hypertension_analysis") > execution_order.index(
        "hypertension_router"
    )
    assert execution_order.index("anemia_analysis") > execution_order.index(
        "anemia_router"
    )


def test_flow_name():
    class MyFlow(Flow):
        name = "MyFlow"

        @start()
        def start(self):
            return "Hello, world!"

    flow = MyFlow()
    assert flow.name == "MyFlow"


def test_flow_custom_name_overrides_class_name_in_events():
    class InternalFlowClass(Flow):
        name = "PublicName"

        @start()
        def begin(self):
            return "done"

    received = []

    with crewai_event_bus.scoped_handlers():
        @crewai_event_bus.on(FlowStartedEvent)
        def handle(source, event):
            received.append(event)

        InternalFlowClass().kickoff()

    assert received[0].flow_name == "PublicName"


def test_nested_and_or_conditions():
    """Test nested conditions like or_(and_(A, B), and_(C, D)).

    Reproduces bug from issue #3719 where nested conditions are flattened,
    causing premature execution.
    """
    execution_order = []

    class NestedConditionFlow(Flow):
        @start()
        def method_1(self):
            execution_order.append("method_1")

        @listen(method_1)
        def method_2(self):
            execution_order.append("method_2")

        @router(method_2)
        def method_3(self):
            execution_order.append("method_3")
            # Choose b_condition path
            return "b_condition"

        @listen("b_condition")
        def method_5(self):
            execution_order.append("method_5")

        @listen(method_5)
        async def method_4(self):
            execution_order.append("method_4")

        @listen(or_("a_condition", "b_condition"))
        async def method_6(self):
            execution_order.append("method_6")

        @listen(
            or_(
                and_("a_condition", method_6),
                and_(method_6, method_4),
            )
        )
        def method_7(self):
            execution_order.append("method_7")

        @listen(method_7)
        async def method_8(self):
            execution_order.append("method_8")

    flow = NestedConditionFlow()
    flow.kickoff()

    assert "method_1" in execution_order
    assert "method_2" in execution_order
    assert "method_3" in execution_order
    assert "method_5" in execution_order
    assert "method_4" in execution_order
    assert "method_6" in execution_order
    assert "method_7" in execution_order
    assert "method_8" in execution_order

    # Critical assertion: method_7 should only execute AFTER both method_6 AND method_4
    # Since b_condition was returned, method_6 triggers on b_condition
    # method_7 requires: (a_condition AND method_6) OR (method_6 AND method_4)
    assert execution_order.index("method_7") > execution_order.index("method_6")
    assert execution_order.index("method_7") > execution_order.index("method_4")

    # method_8 should execute after method_7
    assert execution_order.index("method_8") > execution_order.index("method_7")


def test_diamond_dependency_pattern():
    """Test diamond pattern where two parallel paths converge at a final step."""
    execution_order = []

    class DiamondFlow(Flow):
        @start()
        def start(self):
            execution_order.append("start")
            return "started"

        @listen(start)
        def path_a(self):
            execution_order.append("path_a")
            return "a_done"

        @listen(start)
        def path_b(self):
            execution_order.append("path_b")
            return "b_done"

        @listen(and_(path_a, path_b))
        def converge(self):
            execution_order.append("converge")
            return "converged"

    flow = DiamondFlow()
    flow.kickoff()

    assert execution_order[0] == "start"

    assert "path_a" in execution_order
    assert "path_b" in execution_order
    assert execution_order.index("path_a") > execution_order.index("start")
    assert execution_order.index("path_b") > execution_order.index("start")

    # Converge should be last and after both paths
    assert execution_order[-1] == "converge"
    assert execution_order.index("converge") > execution_order.index("path_a")
    assert execution_order.index("converge") > execution_order.index("path_b")


def test_router_cascade_chain():
    """Test a chain of routers where each router triggers the next."""
    execution_order = []

    class RouterCascadeFlow(Flow):
        def __init__(self):
            super().__init__()
            self.state["level"] = 1

        @start()
        def begin(self):
            execution_order.append("begin")
            return "started"

        @router(begin)
        def router_level_1(self):
            execution_order.append("router_level_1")
            return "level_1_path"

        @listen("level_1_path")
        def process_level_1(self):
            execution_order.append("process_level_1")
            self.state["level"] = 2
            return "level_1_done"

        @router(process_level_1)
        def router_level_2(self):
            execution_order.append("router_level_2")
            return "level_2_event"

        @listen("level_2_event")
        def process_level_2(self):
            execution_order.append("process_level_2")
            self.state["level"] = 3
            return "level_2_done"

        @router(process_level_2)
        def router_level_3(self):
            execution_order.append("router_level_3")
            return "final_event"

        @listen("final_event")
        def finalize(self):
            execution_order.append("finalize")
            return "complete"

    flow = RouterCascadeFlow()
    flow.kickoff()

    expected_order = [
        "begin",
        "router_level_1",
        "process_level_1",
        "router_level_2",
        "process_level_2",
        "router_level_3",
        "finalize",
    ]

    assert execution_order == expected_order
    assert flow.state["level"] == 3


def test_complex_and_or_branching():
    """Test complex branching with multiple AND and OR conditions."""
    execution_order = []

    class ComplexBranchingFlow(Flow):
        @start()
        def init(self):
            execution_order.append("init")

        @listen(init)
        def branch_1a(self):
            execution_order.append("branch_1a")

        @listen(init)
        def branch_1b(self):
            execution_order.append("branch_1b")

        @listen(init)
        def branch_1c(self):
            execution_order.append("branch_1c")

        # Requires 1a AND 1b (ignoring 1c)
        @listen(and_(branch_1a, branch_1b))
        def branch_2a(self):
            execution_order.append("branch_2a")

        # Requires any of 1a, 1b, or 1c
        @listen(or_(branch_1a, branch_1b, branch_1c))
        def branch_2b(self):
            execution_order.append("branch_2b")

        # Final step requires 2a AND 2b
        @listen(and_(branch_2a, branch_2b))
        def final(self):
            execution_order.append("final")

    flow = ComplexBranchingFlow()
    flow.kickoff()

    assert "init" in execution_order
    assert "branch_1a" in execution_order
    assert "branch_1b" in execution_order
    assert "branch_1c" in execution_order
    assert "branch_2a" in execution_order
    assert "branch_2b" in execution_order
    assert "final" in execution_order

    assert execution_order.index("branch_2a") > execution_order.index("branch_1a")
    assert execution_order.index("branch_2a") > execution_order.index("branch_1b")

    # branch_2b should trigger after at least one of 1a, 1b, or 1c
    min_branch_1_index = min(
        execution_order.index("branch_1a"),
        execution_order.index("branch_1b"),
        execution_order.index("branch_1c"),
    )
    assert execution_order.index("branch_2b") > min_branch_1_index


    # Final should be after both 2a and 2b
    # Note: we don't assert final is last because branch_1c has no downstream
    # dependencies and can complete after final due to parallel execution
    assert execution_order.index("final") > execution_order.index("branch_2a")
    assert execution_order.index("final") > execution_order.index("branch_2b")


def test_conditional_router_events_exclusivity():
    """Test that only the returned router event activates, not all events."""
    execution_order = []

    class ConditionalRouterFlow(Flow):
        def __init__(self):
            super().__init__()
            self.state["condition"] = "take_event_b"

        @start()
        def begin(self):
            execution_order.append("begin")

        @router(begin)
        def decision_point(self):
            execution_order.append("decision_point")
            if self.state["condition"] == "take_event_a":
                return "event_a"
            elif self.state["condition"] == "take_event_b":
                return "event_b"
            else:
                return "event_c"

        @listen("event_a")
        def handle_event_a(self):
            execution_order.append("handle_event_a")

        @listen("event_b")
        def handle_event_b(self):
            execution_order.append("handle_event_b")

        @listen("event_c")
        def handle_event_c(self):
            execution_order.append("handle_event_c")

    flow = ConditionalRouterFlow()
    flow.kickoff()

    assert "begin" in execution_order
    assert "decision_point" in execution_order
    assert "handle_event_b" in execution_order
    assert "handle_event_a" not in execution_order
    assert "handle_event_c" not in execution_order


def test_and_join_waits_for_parallel_branches():
    """Test that sibling branches complete before a joined listener runs.

    Branches triggered by the same parent execute in parallel for efficiency.
    Shared state updates are not guaranteed to be atomic, so this test uses a
    locked local recorder instead of branch state mutation.
    """
    execution_order = []
    execution_order_lock = threading.Lock()

    def record(method_name: str) -> None:
        with execution_order_lock:
            execution_order.append(method_name)

    class StateConsistencyFlow(Flow):
        @start()
        def init(self):
            record("init")

        @listen(init)
        def branch_a(self):
            record("branch_a")

        @listen(init)
        def branch_b(self):
            record("branch_b")

        @listen(and_(branch_a, branch_b))
        def verify_state(self):
            record("verify_state")

    flow = StateConsistencyFlow()
    flow.kickoff()

    assert "branch_a" in execution_order
    assert "branch_b" in execution_order
    assert "verify_state" in execution_order

    assert execution_order.index("branch_a") < execution_order.index("verify_state")
    assert execution_order.index("branch_b") < execution_order.index("verify_state")


def test_deeply_nested_conditions():
    """Test deeply nested AND/OR conditions to ensure proper evaluation."""
    execution_order = []

    class DeeplyNestedFlow(Flow):
        @start()
        def a(self):
            execution_order.append("a")

        @start()
        def b(self):
            execution_order.append("b")

        @start()
        def c(self):
            execution_order.append("c")

        @start()
        def d(self):
            execution_order.append("d")

        # Nested: (a AND b) OR (c AND d)
        @listen(or_(and_(a, b), and_(c, d)))
        def result(self):
            execution_order.append("result")

    flow = DeeplyNestedFlow()
    flow.kickoff()

    assert "a" in execution_order
    assert "b" in execution_order
    assert "c" in execution_order
    assert "d" in execution_order

    # - Both a AND b have completed, OR
    # - Both c AND d have completed
    assert "result" in execution_order
    result_idx = execution_order.index("result")
    a_idx = execution_order.index("a")
    b_idx = execution_order.index("b")
    c_idx = execution_order.index("c")
    d_idx = execution_order.index("d")

    # Result must come after at least one complete AND group
    and_ab_satisfied = result_idx > a_idx and result_idx > b_idx
    and_cd_satisfied = result_idx > c_idx and result_idx > d_idx
    assert and_ab_satisfied or and_cd_satisfied


def test_or_branch_does_not_leave_stale_and_state():
    fired = []

    class StaleStateFlow(Flow):
        @start()
        def begin(self):
            pass

        @listen(begin)
        def a(self):
            pass

        @listen(begin)
        def c(self):
            pass

        @listen(and_(a, c))
        def x(self):
            pass

        @listen(or_(and_("a", "x"), and_("c", "y")))
        def joined(self):
            fired.append("joined")

        @router(joined)
        def emit_y(self):
            return "y"

    StaleStateFlow().kickoff()

    assert fired == ["joined"]


def test_and_branch_inside_or_does_not_race():
    execution_order = []

    class DiamondWithFallbackFlow(Flow):
        @start()
        def go(self):
            execution_order.append("go")

        @listen(go)
        def a(self):
            execution_order.append("a")

        @listen(go)
        def b(self):
            execution_order.append("b")

        @listen(or_(and_(a, b), "fallback"))
        def done(self):
            execution_order.append("done")

    DiamondWithFallbackFlow().kickoff()

    assert "done" in execution_order
    assert execution_order.index("done") > execution_order.index("a")
    assert execution_order.index("done") > execution_order.index("b")


def test_mixed_sync_async_execution_order():
    """Test that execution order is preserved with mixed sync/async methods."""
    execution_order = []

    class MixedSyncAsyncFlow(Flow):
        @start()
        def sync_start(self):
            execution_order.append("sync_start")

        @listen(sync_start)
        async def async_step_1(self):
            execution_order.append("async_step_1")
            await asyncio.sleep(0.01)

        @listen(async_step_1)
        def sync_step_2(self):
            execution_order.append("sync_step_2")

        @listen(sync_step_2)
        async def async_step_3(self):
            execution_order.append("async_step_3")
            await asyncio.sleep(0.01)

        @listen(async_step_3)
        def sync_final(self):
            execution_order.append("sync_final")

    flow = MixedSyncAsyncFlow()
    asyncio.run(flow.kickoff_async())

    expected_order = [
        "sync_start",
        "async_step_1",
        "sync_step_2",
        "async_step_3",
        "sync_final",
    ]

    assert execution_order == expected_order


def test_flow_copy_state_with_unpickleable_objects():
    """Test that _copy_state handles unpickleable objects like RLock.

    Regression test for issue #3828: Flow should not crash when state contains
    objects that cannot be deep copied (like threading.RLock).
    """

    class StateWithRLock(BaseModel):
        counter: int = 0
        lock: Optional[threading.RLock] = None

    class FlowWithRLock(Flow[StateWithRLock]):
        @start()
        def step_1(self):
            self.state.counter += 1

        @listen(step_1)
        def step_2(self):
            self.state.counter += 1

    flow = FlowWithRLock(initial_state=StateWithRLock())
    flow._state.lock = threading.RLock()

    copied_state = flow._copy_state()
    assert copied_state.counter == 0
    assert copied_state.lock is not None


def test_flow_copy_state_with_nested_unpickleable_objects():
    """Test that _copy_state handles unpickleable objects nested in containers.

    Regression test for issue #3828: Verifies that unpickleable objects
    nested inside dicts/lists in state don't cause crashes.
    """

    class NestedState(BaseModel):
        data: dict = {}
        items: list = []

    class FlowWithNestedUnpickleable(Flow[NestedState]):
        @start()
        def step_1(self):
            self.state.data["lock"] = threading.RLock()
            self.state.data["value"] = 42

        @listen(step_1)
        def step_2(self):
            self.state.items.append(threading.Lock())
            self.state.items.append("normal_value")

    flow = FlowWithNestedUnpickleable(initial_state=NestedState())
    flow.kickoff()

    assert flow.state.data["value"] == 42
    assert len(flow.state.items) == 2


def test_flow_copy_state_without_unpickleable_objects():
    """Test that _copy_state still works normally with pickleable objects.

    Ensures that the fallback logic doesn't break normal deep copy behavior.
    """

    class NormalState(BaseModel):
        counter: int = 0
        data: str = ""
        nested: dict = {}

    class NormalFlow(Flow[NormalState]):
        @start()
        def step_1(self):
            self.state.counter = 5
            self.state.data = "test"
            self.state.nested = {"key": "value"}

    flow = NormalFlow(initial_state=NormalState())
    flow.state.counter = 10
    flow.state.data = "modified"
    flow.state.nested["key"] = "modified"

    copied_state = flow._copy_state()
    assert copied_state.counter == 10
    assert copied_state.data == "modified"
    assert copied_state.nested["key"] == "modified"

    flow.state.nested["key"] = "changed_after_copy"
    assert copied_state.nested["key"] == "modified"


def test_flow_declaration_default_isolates_nested_values():
    """Flows built from one declaration must not share nested defaults."""
    declaration = """
schema: crewai.flow/v1
name: WalletFlow
state:
  type: dict
  default:
    wallet:
      expenses: []
methods:
  buy:
    start: true
    do:
      call: expression
      expr: "1"
"""
    definition = FlowDefinition.from_declaration(contents=declaration)
    marketing = Flow.from_declaration(contents=definition)
    engineering = Flow.from_declaration(contents=definition)

    marketing.state["wallet"]["expenses"].append(40)

    assert engineering.state["wallet"]["expenses"] == []
    assert definition.state.default["wallet"]["expenses"] == []
    assert (
        marketing.state["wallet"]["expenses"]
        is not engineering.state["wallet"]["expenses"]
    )


def test_flow_json_schema_declaration_default_isolates_nested_values():
    """JSON Schema state defaults must not share nested containers."""
    declaration = """
schema: crewai.flow/v1
name: WalletFlow
state:
  type: json_schema
  default:
    wallet:
      expenses: []
  json_schema:
    type: object
    properties:
      wallet:
        type: object
methods:
  buy:
    start: true
    do:
      call: expression
      expr: "1"
"""
    definition = FlowDefinition.from_declaration(contents=declaration)
    marketing = Flow.from_declaration(contents=definition)
    engineering = Flow.from_declaration(contents=definition)

    marketing.state.wallet["expenses"].append(40)

    assert engineering.state.wallet["expenses"] == []
    assert definition.state.default["wallet"]["expenses"] == []
    assert (
        marketing.state.wallet["expenses"]
        is not engineering.state.wallet["expenses"]
    )


def test_flow_copy_state_with_dict_state():
    """Test that _copy_state works with dict-based states."""

    class DictFlow(Flow[dict]):
        @start()
        def step_1(self):
            self.state["counter"] = 1

    flow = DictFlow()
    flow.state["test"] = "value"

    copied_state = flow._copy_state()
    assert copied_state["test"] == "value"

    flow.state["test"] = "modified"
    assert copied_state["test"] == "value"


class TestFlowAkickoff:
    """Tests for the native async akickoff method."""

    @pytest.mark.asyncio
    async def test_akickoff_basic(self):
        """Test basic akickoff execution."""
        execution_order = []

        class SimpleFlow(Flow):
            @start()
            def step_1(self):
                execution_order.append("step_1")
                return "step_1_result"

            @listen(step_1)
            def step_2(self, result):
                execution_order.append("step_2")
                return "final_result"

        flow = SimpleFlow()
        result = await flow.akickoff()

        assert execution_order == ["step_1", "step_2"]
        assert result == "final_result"

    @pytest.mark.asyncio
    async def test_akickoff_with_inputs(self):
        """Test akickoff with inputs."""

        class InputFlow(Flow):
            @start()
            def process_input(self):
                return self.state.get("value", "default")

        flow = InputFlow()
        result = await flow.akickoff(inputs={"value": "custom_value"})

        assert result == "custom_value"

    @pytest.mark.asyncio
    async def test_akickoff_with_async_methods(self):
        """Test akickoff with async flow methods."""
        execution_order = []

        class AsyncMethodFlow(Flow):
            @start()
            async def async_step_1(self):
                execution_order.append("async_step_1")
                await asyncio.sleep(0.01)
                return "async_result"

            @listen(async_step_1)
            async def async_step_2(self, result):
                execution_order.append("async_step_2")
                await asyncio.sleep(0.01)
                return f"final_{result}"

        flow = AsyncMethodFlow()
        result = await flow.akickoff()

        assert execution_order == ["async_step_1", "async_step_2"]
        assert result == "final_async_result"

    @pytest.mark.asyncio
    async def test_akickoff_equivalent_to_kickoff_async(self):
        """Test that akickoff produces the same results as kickoff_async."""
        execution_order_akickoff = []
        execution_order_kickoff_async = []

        class TestFlow(Flow):
            def __init__(self, execution_list):
                super().__init__()
                self._execution_list = execution_list

            @start()
            def step_1(self):
                self._execution_list.append("step_1")
                return "result_1"

            @listen(step_1)
            def step_2(self, result):
                self._execution_list.append("step_2")
                return "result_2"

        flow1 = TestFlow(execution_order_akickoff)
        result1 = await flow1.akickoff()

        flow2 = TestFlow(execution_order_kickoff_async)
        result2 = await flow2.kickoff_async()

        assert execution_order_akickoff == execution_order_kickoff_async
        assert result1 == result2

    @pytest.mark.asyncio
    async def test_akickoff_with_multiple_starts(self):
        """Test akickoff with multiple start methods."""
        execution_order = []

        class MultiStartFlow(Flow):
            @start()
            def start_a(self):
                execution_order.append("start_a")

            @start()
            def start_b(self):
                execution_order.append("start_b")

        flow = MultiStartFlow()
        await flow.akickoff()

        assert "start_a" in execution_order
        assert "start_b" in execution_order

    @pytest.mark.asyncio
    async def test_akickoff_with_router(self):
        """Test akickoff with router method."""
        execution_order = []

        class RouterFlow(Flow):
            @start()
            def begin(self):
                execution_order.append("begin")
                return "data"

            @router(begin)
            def route(self, data):
                execution_order.append("route")
                return "PATH_A"

            @listen("PATH_A")
            def handle_path_a(self):
                execution_order.append("path_a")
                return "path_a_result"

        flow = RouterFlow()
        result = await flow.akickoff()

        assert execution_order == ["begin", "route", "path_a"]
        assert result == "path_a_result"


def test_cyclic_flow_or_listeners_fire_every_iteration():
    """Test that or_() listeners reset between cycle iterations through a router.

    Regression test for a bug where _fired_or_listeners was not cleared when
    cycles loop through a router/listener instead of a @start method, causing
    or_() listeners to permanently suppress after the first iteration.

    Pattern: router classifies → routes to ONE of several handlers → or_()
    merge downstream → cycle back. Only one handler fires per iteration, but
    the or_() merge must still fire every time.
    """
    execution_order = []

    class CyclicOrFlow(Flow):
        iteration = 0
        max_iterations = 3

        @start()
        def begin(self):
            execution_order.append("begin")

        @router(or_(begin, "loop_back"))
        def route(self):
            self.iteration += 1
            execution_order.append(f"route_{self.iteration}")
            if self.iteration <= self.max_iterations:
                # Alternate between handlers on each iteration
                return "type_a" if self.iteration % 2 == 1 else "type_b"
            return "done"

        @listen("type_a")
        def handler_a(self):
            execution_order.append(f"handler_a_{self.iteration}")

        @listen("type_b")
        def handler_b(self):
            execution_order.append(f"handler_b_{self.iteration}")

        # This or_() listener must fire on EVERY iteration, not just the first
        @listen(or_(handler_a, handler_b))
        def merge(self):
            execution_order.append(f"merge_{self.iteration}")

        @listen(merge)
        def loop_back(self):
            execution_order.append(f"loop_back_{self.iteration}")

    flow = CyclicOrFlow()
    flow.kickoff()

    # merge must have fired once per iteration (3 times total)
    merge_events = [e for e in execution_order if e.startswith("merge_")]
    assert len(merge_events) == 3, (
        f"or_() listener 'merge' should fire every iteration, "
        f"got {len(merge_events)} fires: {execution_order}"
    )

    # loop_back must have also fired every iteration
    loop_back_events = [e for e in execution_order if e.startswith("loop_back_")]
    assert len(loop_back_events) == 3, (
        f"'loop_back' should fire every iteration, "
        f"got {len(loop_back_events)} fires: {execution_order}"
    )

    handler_a_events = [e for e in execution_order if e.startswith("handler_a_")]
    handler_b_events = [e for e in execution_order if e.startswith("handler_b_")]
    assert len(handler_a_events) == 2  # iterations 1 and 3
    assert len(handler_b_events) == 1


def test_cyclic_flow_multiple_or_listeners_fire_every_iteration():
    """Test that multiple or_() listeners all reset between cycle iterations.

    Mirrors a real-world pattern: a router classifies messages, handlers process
    them, then both a 'send' step (or_ on handlers) and a 'store' step (or_ on
    router outputs) must fire on every loop iteration.
    """
    execution_order = []

    class MultiOrCyclicFlow(Flow):
        iteration = 0
        max_iterations = 3

        @start()
        def begin(self):
            execution_order.append("begin")

        @router(or_(begin, "capture"))
        def classify(self):
            self.iteration += 1
            execution_order.append(f"classify_{self.iteration}")
            if self.iteration <= self.max_iterations:
                return "type_a"
            return "exit"

        @listen("type_a")
        def handle_type_a(self):
            execution_order.append(f"handle_a_{self.iteration}")

        # or_() listener on router output strings — must fire every iteration
        @listen(or_("type_a", "type_b", "type_c"))
        def store(self):
            execution_order.append(f"store_{self.iteration}")

        # or_() listener on handler methods — must fire every iteration
        @listen(or_(handle_type_a,))
        def send(self):
            execution_order.append(f"send_{self.iteration}")

        @listen("send")
        def capture(self):
            execution_order.append(f"capture_{self.iteration}")

    flow = MultiOrCyclicFlow()
    flow.kickoff()

    for method in ["store", "send", "capture"]:
        events = [e for e in execution_order if e.startswith(f"{method}_")]
        assert len(events) == 3, (
            f"'{method}' should fire every iteration, "
            f"got {len(events)} fires: {execution_order}"
        )


def test_cyclic_flow_works_with_persist_and_id_input():
    """Cyclic router flows must complete all iterations when persistence is
    enabled and 'id' is passed in inputs.

    Regression test: passing ``inputs={"id": ...}`` with a persistence backend
    previously caused ``_is_execution_resuming`` to be set even though
    ``_completed_methods`` was empty.  The flag was never cleared during
    execution, so on the second cycle iteration the resumption path in
    ``_execute_single_listener`` short-circuited the router with ``(None, None)``
    and the flow silently terminated after a single iteration.
    """
    from uuid import uuid4

    from crewai.flow.persistence import SQLiteFlowPersistence

    execution_order: list[str] = []

    class PersistCyclicFlow(Flow):
        iteration: int = 0
        max_iterations: int = 3

        @start()
        def begin(self):
            execution_order.append("begin")

        @router(or_(begin, "capture"))
        def classify(self):
            self.iteration += 1
            execution_order.append(f"classify_{self.iteration}")
            if self.iteration <= self.max_iterations:
                return "type_a"
            return "exit"

        @listen("type_a")
        def handle(self):
            execution_order.append(f"handle_{self.iteration}")

        @listen(or_(handle,))
        def send(self):
            execution_order.append(f"send_{self.iteration}")

        @listen("send")
        def capture(self):
            execution_order.append(f"capture_{self.iteration}")

        @listen("exit")
        def finish(self):
            execution_order.append("finish")

    persistence = SQLiteFlowPersistence()
    flow = PersistCyclicFlow(persistence=persistence)
    flow.kickoff(inputs={"id": str(uuid4())})

    assert "finish" in execution_order, (
        f"Flow should have reached 'finish', got: {execution_order}"
    )
    classify_events = [e for e in execution_order if e.startswith("classify_")]
    assert len(classify_events) == 4, (
        f"'classify' should fire 4 times (3 cycles + exit), "
        f"got {len(classify_events)}: {execution_order}"
    )
    for method in ["handle", "send", "capture"]:
        events = [e for e in execution_order if e.startswith(f"{method}_")]
        assert len(events) == 3, (
            f"'{method}' should fire 3 times, "
            f"got {len(events)}: {execution_order}"
        )


@pytest.mark.timeout(5)
def test_self_listening_method_is_rejected():
    class SelfListenFlow(Flow):
        @start()
        def begin(self):
            return "process"

        @router(begin)
        def route(self):
            return "process"

        @listen("process")
        def process(self):
            pass

    with pytest.raises(ValueError, match="Invalid flow definition for SelfListenFlow"):
        SelfListenFlow.flow_definition()


def test_or_condition_self_listen_is_rejected():
    class OrSelfListenFlow(Flow):
        @start()
        def begin(self):
            return "process"

        @router(begin)
        def route(self):
            return "process"

        @listen(or_("other_trigger", "process"))
        def process(self):
            pass

    with pytest.raises(ValueError, match="Invalid flow definition for OrSelfListenFlow"):
        OrSelfListenFlow.flow_definition()


def test_router_self_listening_method_is_rejected():
    class RouterSelfListenFlow(Flow):
        @start()
        def begin(self):
            return "route"

        @router("route")
        def route(self):
            return "done"

    with pytest.raises(ValueError, match="Invalid flow definition for RouterSelfListenFlow"):
        RouterSelfListenFlow.flow_definition()


class ListState(BaseModel):
    items: list = []


class DictState(BaseModel):
    data: dict = {}


class _ListFlow(Flow[ListState]):
    @start()
    def populate(self):
        self.state.items = [3, 1, 4, 1, 5, 9, 2, 6]


class _DictFlow(Flow[DictState]):
    @start()
    def populate(self):
        self.state.data = {"a": 1, "b": 2, "c": 3}


def _make_list_flow():
    flow = _ListFlow()
    flow.kickoff()
    return flow


def _make_dict_flow():
    flow = _DictFlow()
    flow.kickoff()
    return flow


def test_locked_list_proxy_index():
    flow = _make_list_flow()
    assert flow.state.items.index(4) == 2
    assert flow.state.items.index(1, 2) == 3


def test_locked_list_proxy_index_missing_raises():
    flow = _make_list_flow()
    with pytest.raises(ValueError):
        flow.state.items.index(999)


def test_locked_list_proxy_count():
    flow = _make_list_flow()
    assert flow.state.items.count(1) == 2
    assert flow.state.items.count(999) == 0


def test_locked_list_proxy_sort():
    flow = _make_list_flow()
    flow.state.items.sort()
    assert list(flow.state.items) == [1, 1, 2, 3, 4, 5, 6, 9]


def test_locked_list_proxy_sort_reverse():
    flow = _make_list_flow()
    flow.state.items.sort(reverse=True)
    assert list(flow.state.items) == [9, 6, 5, 4, 3, 2, 1, 1]


def test_locked_list_proxy_sort_key():
    flow = _make_list_flow()
    flow.state.items.sort(key=lambda x: -x)
    assert list(flow.state.items) == [9, 6, 5, 4, 3, 2, 1, 1]


def test_locked_list_proxy_reverse():
    flow = _make_list_flow()
    original = list(flow.state.items)
    flow.state.items.reverse()
    assert list(flow.state.items) == list(reversed(original))


def test_locked_list_proxy_copy():
    flow = _make_list_flow()
    copied = flow.state.items.copy()
    assert copied == [3, 1, 4, 1, 5, 9, 2, 6]
    assert isinstance(copied, list)
    copied.append(999)
    assert 999 not in flow.state.items


def test_locked_list_proxy_add():
    flow = _make_list_flow()
    result = flow.state.items + [10, 11]
    assert result == [3, 1, 4, 1, 5, 9, 2, 6, 10, 11]
    assert len(flow.state.items) == 8


def test_locked_list_proxy_radd():
    flow = _make_list_flow()
    result = [0] + flow.state.items
    assert result[0] == 0
    assert len(result) == 9


def test_locked_list_proxy_iadd():
    flow = _make_list_flow()
    flow.state.items += [10]
    assert 10 in flow.state.items
    # Verify no deadlock: mutations must still work after +=
    flow.state.items.append(99)
    assert 99 in flow.state.items


def test_locked_list_proxy_mul():
    flow = _make_list_flow()
    result = flow.state.items * 2
    assert len(result) == 16


def test_locked_list_proxy_rmul():
    flow = _make_list_flow()
    result = 2 * flow.state.items
    assert len(result) == 16


def test_locked_list_proxy_reversed():
    flow = _make_list_flow()
    original = list(flow.state.items)
    assert list(reversed(flow.state.items)) == list(reversed(original))


def test_locked_dict_proxy_copy():
    flow = _make_dict_flow()
    copied = flow.state.data.copy()
    assert copied == {"a": 1, "b": 2, "c": 3}
    assert isinstance(copied, dict)
    copied["z"] = 99
    assert "z" not in flow.state.data


def test_locked_dict_proxy_or():
    flow = _make_dict_flow()
    result = flow.state.data | {"d": 4}
    assert result == {"a": 1, "b": 2, "c": 3, "d": 4}
    assert "d" not in flow.state.data


def test_locked_dict_proxy_ror():
    flow = _make_dict_flow()
    result = {"z": 0} | flow.state.data
    assert result == {"z": 0, "a": 1, "b": 2, "c": 3}


def test_locked_dict_proxy_ior():
    flow = _make_dict_flow()
    flow.state.data |= {"d": 4}
    assert flow.state.data["d"] == 4
    # Verify no deadlock: mutations must still work after |=
    flow.state.data["e"] = 5
    assert flow.state.data["e"] == 5


def test_locked_dict_proxy_reversed():
    flow = _make_dict_flow()
    assert list(reversed(flow.state.data)) == ["c", "b", "a"]


def test_flow_drains_pending_memory_saves_before_finished_event(tmp_path):
    """Background memory saves must finish (and emit their completion events)
    before FlowFinishedEvent, otherwise listeners that tear down on
    flow-finished (e.g. telemetry sessions) see the save span as orphaned."""
    import time

    from crewai.memory.unified_memory import Memory

    order: list[str] = []

    def slow_save():
        time.sleep(0.3)
        order.append("save-done")

    class MemoryFlow(Flow):
        @start()
        def step_1(self):
            self.memory._submit_save(slow_save)
            return "done"

    flow = MemoryFlow(memory=Memory(storage=str(tmp_path / "flow-mem")))

    finished = threading.Event()

    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(FlowFinishedEvent)
        def on_finished(_source, _event):
            order.append("flow-finished")
            finished.set()

        flow.kickoff()

        assert finished.wait(timeout=5)

    assert order.index("save-done") < order.index("flow-finished")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing_step", "expected_error"),
    [
        ("drain_memory_writes", "drain_memory_writes boom"),
        ("event_bus_flush", "event_bus.flush boom"),
    ],
)
async def test_kickoff_async_finally_cleanup_survives_cleanup_exception(
    monkeypatch, failing_step: str, expected_error: str
):
    """If _drain_memory_writes() or crewai_event_bus.flush() raises during
    kickoff_async cleanup, the exception must propagate while all remaining
    cleanup steps (listener detach, ContextVar resets, OTel detach, trace end,
    and runtime scope exit) still execute."""
    from opentelemetry import baggage

    import crewai.flow.runtime as flow_runtime
    from crewai.flow.flow_context import (
        current_flow_defer_trace_finalization,
        current_flow_id,
        current_flow_name,
        current_flow_request_id,
    )

    class SimpleFlow(Flow):
        @start()
        def step_1(self) -> str:
            return "ok"

    flow = SimpleFlow()

    prev_flow_id = current_flow_id.get()
    prev_flow_name = current_flow_name.get()
    prev_request_id = current_flow_request_id.get()
    prev_defer = current_flow_defer_trace_finalization.get()
    prev_flow_inputs = baggage.get_baggage("flow_inputs")

    detach_listener_calls = 0
    orig_detach_listener = flow._detach_usage_aggregation_listener

    def spy_detach_listener() -> None:
        nonlocal detach_listener_calls
        detach_listener_calls += 1
        orig_detach_listener()

    otel_detach_calls = 0
    orig_otel_detach = flow_runtime.detach

    def spy_otel_detach(token) -> None:
        nonlocal otel_detach_calls
        otel_detach_calls += 1
        orig_otel_detach(token)

    end_trace_calls = 0
    orig_end_trace = flow._end_trace_execution

    def spy_end_trace(token) -> None:
        nonlocal end_trace_calls
        end_trace_calls += 1
        orig_end_trace(token)

    exit_scope_calls = 0
    orig_exit_scope = crewai_event_bus._exit_runtime_scope

    def spy_exit_scope(scope) -> None:
        nonlocal exit_scope_calls
        exit_scope_calls += 1
        orig_exit_scope(scope)

    monkeypatch.setattr(
        flow, "_detach_usage_aggregation_listener", spy_detach_listener
    )
    monkeypatch.setattr(flow_runtime, "detach", spy_otel_detach)
    monkeypatch.setattr(flow, "_end_trace_execution", spy_end_trace)
    monkeypatch.setattr(crewai_event_bus, "_exit_runtime_scope", spy_exit_scope)

    def _raise_cleanup_error(*_args, **_kwargs) -> None:
        raise RuntimeError(expected_error)

    if failing_step == "drain_memory_writes":
        monkeypatch.setattr(flow, "_drain_memory_writes", _raise_cleanup_error)
    else:
        monkeypatch.setattr(crewai_event_bus, "flush", _raise_cleanup_error)

    with pytest.raises(RuntimeError, match=expected_error):
        await flow.kickoff_async(inputs={"key": "value"})

    assert current_flow_id.get() == prev_flow_id
    assert current_flow_name.get() == prev_flow_name
    assert current_flow_request_id.get() == prev_request_id
    assert current_flow_defer_trace_finalization.get() == prev_defer
    assert baggage.get_baggage("flow_inputs") == prev_flow_inputs

    assert detach_listener_calls == 1
    assert flow._usage_aggregation_handler is None
    assert otel_detach_calls == 2
    assert end_trace_calls == 1
    assert exit_scope_calls == 1


@pytest.mark.asyncio
async def test_kickoff_async_body_and_cleanup_both_raise_still_runs_all_cleanup(
    monkeypatch,
):
    """When both the flow body and a cleanup step raise, the cleanup exception
    propagates with the original body exception chained as __context__ (matching
    native finally semantics), while all remaining cleanup steps still run."""
    from opentelemetry import baggage

    import crewai.flow.runtime as flow_runtime
    from crewai.flow.flow_context import (
        current_flow_defer_trace_finalization,
        current_flow_id,
        current_flow_name,
        current_flow_request_id,
    )

    class FailingFlow(Flow):
        @start()
        def step_1(self) -> str:
            raise ValueError("flow body boom")

    flow = FailingFlow()

    prev_flow_id = current_flow_id.get()
    prev_flow_name = current_flow_name.get()
    prev_request_id = current_flow_request_id.get()
    prev_defer = current_flow_defer_trace_finalization.get()
    prev_flow_inputs = baggage.get_baggage("flow_inputs")

    detach_listener_calls = 0
    orig_detach_listener = flow._detach_usage_aggregation_listener

    def spy_detach_listener() -> None:
        nonlocal detach_listener_calls
        detach_listener_calls += 1
        orig_detach_listener()

    otel_detach_calls = 0
    orig_otel_detach = flow_runtime.detach

    def spy_otel_detach(token) -> None:
        nonlocal otel_detach_calls
        otel_detach_calls += 1
        orig_otel_detach(token)

    end_trace_calls = 0
    orig_end_trace = flow._end_trace_execution

    def spy_end_trace(token) -> None:
        nonlocal end_trace_calls
        end_trace_calls += 1
        orig_end_trace(token)

    exit_scope_calls = 0
    orig_exit_scope = crewai_event_bus._exit_runtime_scope

    def spy_exit_scope(scope) -> None:
        nonlocal exit_scope_calls
        exit_scope_calls += 1
        orig_exit_scope(scope)

    def _raise_cleanup_error(*_args, **_kwargs) -> None:
        raise RuntimeError("cleanup boom")

    monkeypatch.setattr(
        flow, "_detach_usage_aggregation_listener", spy_detach_listener
    )
    monkeypatch.setattr(flow_runtime, "detach", spy_otel_detach)
    monkeypatch.setattr(flow, "_end_trace_execution", spy_end_trace)
    monkeypatch.setattr(crewai_event_bus, "_exit_runtime_scope", spy_exit_scope)
    monkeypatch.setattr(flow, "_drain_memory_writes", _raise_cleanup_error)

    with pytest.raises(RuntimeError, match="cleanup boom") as exc_info:
        await flow.kickoff_async(inputs={"key": "value"})

    assert isinstance(exc_info.value.__context__, ValueError)
    assert str(exc_info.value.__context__) == "flow body boom"

    assert current_flow_id.get() == prev_flow_id
    assert current_flow_name.get() == prev_flow_name
    assert current_flow_request_id.get() == prev_request_id
    assert current_flow_defer_trace_finalization.get() == prev_defer
    assert baggage.get_baggage("flow_inputs") == prev_flow_inputs

    assert detach_listener_calls == 1
    assert flow._usage_aggregation_handler is None
    assert otel_detach_calls == 2
    assert end_trace_calls == 1
    assert exit_scope_calls == 1


@pytest.mark.asyncio
async def test_resume_async_finally_cleanup_survives_flush_exception(monkeypatch):
    """If crewai_event_bus.flush() raises during resume_async cleanup, the
    exception must propagate while listener detach, current_flow_id reset,
    and trace execution teardown still execute."""
    from crewai.flow.async_feedback.types import PendingFeedbackContext
    from crewai.flow.flow_context import current_flow_id

    class SimpleFlow(Flow):
        @start()
        def step_1(self) -> str:
            return "ok"

    flow = SimpleFlow()
    flow._flow_match_id = flow.flow_id
    flow._pending_feedback_context = PendingFeedbackContext(
        flow_id=flow.flow_id,
        flow_class="SimpleFlow",
        method_name="step_1",
        method_output="draft",
        message="review",
    )

    async def fake_resume_body(
        _feedback: str = "", _hook_state: dict[str, bool] | None = None
    ) -> str:
        return "resumed"

    monkeypatch.setattr(flow, "_resume_async_body", fake_resume_body)

    prev_flow_id = current_flow_id.get()

    detach_listener_calls = 0
    orig_detach_listener = flow._detach_usage_aggregation_listener

    def spy_detach_listener() -> None:
        nonlocal detach_listener_calls
        detach_listener_calls += 1
        orig_detach_listener()

    end_trace_calls = 0
    orig_end_trace = flow._end_trace_execution

    def spy_end_trace(token) -> None:
        nonlocal end_trace_calls
        end_trace_calls += 1
        orig_end_trace(token)

    def _raise_flush(*_args, **_kwargs) -> None:
        raise RuntimeError("resume flush boom")

    monkeypatch.setattr(
        flow, "_detach_usage_aggregation_listener", spy_detach_listener
    )
    monkeypatch.setattr(flow, "_end_trace_execution", spy_end_trace)
    monkeypatch.setattr(crewai_event_bus, "flush", _raise_flush)

    with pytest.raises(RuntimeError, match="resume flush boom"):
        await flow.resume_async("approved")

    assert current_flow_id.get() == prev_flow_id
    assert detach_listener_calls == 1
    assert flow._usage_aggregation_handler is None
    assert end_trace_calls == 1


@pytest.mark.asyncio
async def test_resume_async_body_and_cleanup_both_raise_still_runs_all_cleanup(
    monkeypatch,
):
    """When both the resumed flow body and crewai_event_bus.flush() raise,
    the cleanup exception propagates with the original body exception chained
    as __context__, while all remaining cleanup steps still run."""
    from crewai.flow.async_feedback.types import PendingFeedbackContext
    from crewai.flow.flow_context import current_flow_id

    class SimpleFlow(Flow):
        @start()
        def step_1(self) -> str:
            return "ok"

    flow = SimpleFlow()
    flow._flow_match_id = flow.flow_id
    flow._pending_feedback_context = PendingFeedbackContext(
        flow_id=flow.flow_id,
        flow_class="SimpleFlow",
        method_name="step_1",
        method_output="draft",
        message="review",
    )

    async def failing_resume_body(
        _feedback: str = "", _hook_state: dict[str, bool] | None = None
    ) -> str:
        raise ValueError("resume body boom")

    monkeypatch.setattr(flow, "_resume_async_body", failing_resume_body)

    prev_flow_id = current_flow_id.get()

    detach_listener_calls = 0
    orig_detach_listener = flow._detach_usage_aggregation_listener

    def spy_detach_listener() -> None:
        nonlocal detach_listener_calls
        detach_listener_calls += 1
        orig_detach_listener()

    end_trace_calls = 0
    orig_end_trace = flow._end_trace_execution

    def spy_end_trace(token) -> None:
        nonlocal end_trace_calls
        end_trace_calls += 1
        orig_end_trace(token)

    def _raise_flush(*_args, **_kwargs) -> None:
        raise RuntimeError("resume flush boom")

    monkeypatch.setattr(
        flow, "_detach_usage_aggregation_listener", spy_detach_listener
    )
    monkeypatch.setattr(flow, "_end_trace_execution", spy_end_trace)
    monkeypatch.setattr(crewai_event_bus, "flush", _raise_flush)

    with pytest.raises(RuntimeError, match="resume flush boom") as exc_info:
        await flow.resume_async("approved")

    assert isinstance(exc_info.value.__context__, ValueError)
    assert str(exc_info.value.__context__) == "resume body boom"

    assert current_flow_id.get() == prev_flow_id
    assert detach_listener_calls == 1
    assert flow._usage_aggregation_handler is None
    assert end_trace_calls == 1


def test_subclass_runs_inherited_flow_methods_and_honors_undecorated_override():
    """Inherited @start/@listen methods run; an undecorated override opts out."""
    calls = []

    class BaseFlow(Flow):
        @start()
        def begin(self):
            calls.append("begin")

        @listen(begin)
        def middle(self):
            calls.append("middle")

        @listen(begin)
        def optional(self):
            calls.append("optional")

    class ChildFlow(BaseFlow):
        def optional(self):
            calls.append("child optional")

        @listen("middle")
        def finish(self):
            calls.append("finish")

    ChildFlow().kickoff()

    assert calls == ["begin", "middle", "finish"]
