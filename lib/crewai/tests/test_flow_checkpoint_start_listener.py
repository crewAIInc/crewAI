"""Regression tests for resuming a flow with completed ``@start`` methods.

After ``Flow.from_checkpoint``, listeners of a ``@start`` method that already
completed must receive that start method's own recorded output, not the output
of whichever method finished last.
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
from pathlib import Path
from typing import Any

import pytest

from crewai.flow.flow import Flow, listen, start
from crewai.flow.types import FlowMethodName
from crewai.state.checkpoint_config import CheckpointConfig


@pytest.fixture(autouse=True)
def _fresh_checkpoint_state(monkeypatch: pytest.MonkeyPatch) -> Any:
    from crewai.events.event_bus import crewai_event_bus

    # The root conftest clears the event bus after every test, but the
    # checkpoint listener's register-once flag stays set; reset it so these
    # tests register the checkpoint handlers again.
    monkeypatch.setattr("crewai.state.checkpoint_listener._handlers_registered", False)
    crewai_event_bus.reset_runtime_state()
    yield
    crewai_event_bus.reset_runtime_state()


def _run_restored_flow(
    tmp_path: Path, *, orders_delay: float, customers_delay: float
) -> tuple[list[Any], Any]:
    delays = {"orders": orders_delay, "customers": customers_delay}
    received: list[Any] = []
    fail_once = [True]

    class Report(Flow):
        @start()
        async def load_orders(self) -> str:
            await asyncio.sleep(delays["orders"])
            return "orders: 412 open, 17 late"

        @start()
        async def load_customers(self) -> str:
            await asyncio.sleep(delays["customers"])
            return "customers: 3,120 active"

        @listen(load_orders)
        async def summarize_orders(self, orders: str) -> str:
            received.append(orders)
            await asyncio.sleep(0.5)
            if fail_once:
                fail_once.pop()
                raise RuntimeError("provider unavailable")
            return f"summary of [{orders}]"

    location = str(tmp_path)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        Report(
            checkpoint=CheckpointConfig(
                location=location,
                on_events=["method_execution_finished"],
            )
        ).kickoff()

    latest = max(
        glob.glob(os.path.join(location, "**", "*.json"), recursive=True),
        key=os.path.getmtime,
    )
    entity = json.loads(Path(latest).read_text())["entities"][0]
    assert {"load_orders", "load_customers"} <= set(
        entity["checkpoint_completed_methods"]
    )

    received.clear()
    resumed = Report.from_checkpoint(CheckpointConfig(restore_from=latest))
    result = resumed.kickoff()
    return received, result


def test_resumed_orders_first_listener_gets_orders_output(
    tmp_path: Path,
) -> None:
    received, result = _run_restored_flow(
        tmp_path, orders_delay=0.1, customers_delay=0.3
    )
    assert received == ["orders: 412 open, 17 late"]
    assert result == "summary of [orders: 412 open, 17 late]"


def test_resumed_customers_first_listener_gets_orders_output(
    tmp_path: Path,
) -> None:
    received, result = _run_restored_flow(
        tmp_path, orders_delay=0.3, customers_delay=0.1
    )
    assert received == ["orders: 412 open, 17 late"]
    assert result == "summary of [orders: 412 open, 17 late]"


@pytest.mark.asyncio
async def test_resumed_start_listener_falls_back_to_none_without_own_output() -> None:
    received: list[Any] = []

    class Report(Flow):
        @start()
        async def load_orders(self) -> str:
            return "orders: 412 open, 17 late"

        @listen(load_orders)
        async def summarize_orders(self, orders: Any) -> None:
            received.append(orders)

    flow = Report()
    flow._completed_methods = {FlowMethodName("load_orders")}
    flow._method_outputs = [{"method": "load_customers", "output": "customers"}]
    flow._is_execution_resuming = True

    await flow._execute_start_method(FlowMethodName("load_orders"))

    assert received == [None]
