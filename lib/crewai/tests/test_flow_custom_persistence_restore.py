"""A flow with a custom FlowPersistence keeps it when restored from a checkpoint."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from crewai.flow.flow import Flow, listen, start
from crewai.flow.persistence.base import FlowPersistence


class DictPersistence(FlowPersistence):
    """Application-owned persistence implementing the documented interface."""

    states: dict[str, Any] = {}

    def init_db(self) -> None:
        pass

    def save_state(
        self, flow_uuid: str, method_name: str, state_data: dict[str, Any] | BaseModel
    ) -> None:
        self.states[flow_uuid] = (
            dict(state_data)
            if isinstance(state_data, dict)
            else state_data.model_dump()
        )

    def load_state(self, flow_uuid: str) -> dict[str, Any] | None:
        return self.states.get(flow_uuid)


class OrderFlow(Flow):
    @start()
    def reserve(self) -> None:
        self.state["reserved"] = True

    @listen(reserve)
    def charge(self) -> None:
        self.state["charged"] = True


def test_custom_persistence_survives_serialization_round_trip() -> None:
    flow = OrderFlow(persistence=DictPersistence())

    dumped = flow.model_dump(mode="json")
    restored = OrderFlow.model_validate(dumped)

    assert isinstance(restored.persistence, DictPersistence)
