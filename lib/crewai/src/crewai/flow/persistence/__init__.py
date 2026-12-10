"""
CrewAI Flow Persistence.

This module provides interfaces and implementations for persisting flow states.
"""

from crewai_core.constants import DEFAULT_HISTORY_LIMIT, MAX_HISTORY_LIMIT

from crewai.flow.persistence.base import FlowPersistence, FlowStateHistoryRecord
from crewai.flow.persistence.decorators import persist
from crewai.flow.persistence.sqlite import (
    FlowStateRecord,
    SQLiteFlowPersistence,
    read_flow_state,
)
from crewai.flow.persistence.state_diff import (
    FlowStateChange,
    FlowStateDiff,
    compare_flow_states,
)


__all__ = [
    "DEFAULT_HISTORY_LIMIT",
    "MAX_HISTORY_LIMIT",
    "FlowPersistence",
    "FlowStateChange",
    "FlowStateDiff",
    "FlowStateHistoryRecord",
    "FlowStateRecord",
    "SQLiteFlowPersistence",
    "compare_flow_states",
    "persist",
    "read_flow_state",
]
