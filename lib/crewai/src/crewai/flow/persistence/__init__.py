"""
CrewAI Flow Persistence.

This module provides interfaces and implementations for persisting flow states.
"""

from crewai_core.constants import DEFAULT_HISTORY_LIMIT, MAX_HISTORY_LIMIT
from crewai_core.flow_state_diff import (
    FlowStateChange,
    FlowStateDiff,
    compare_flow_states,
)

from crewai.flow.persistence.base import FlowPersistence, FlowStateHistoryRecord
from crewai.flow.persistence.decorators import persist
from crewai.flow.persistence.sqlite import SQLiteFlowPersistence


__all__ = [
    "DEFAULT_HISTORY_LIMIT",
    "MAX_HISTORY_LIMIT",
    "FlowPersistence",
    "FlowStateChange",
    "FlowStateDiff",
    "FlowStateHistoryRecord",
    "SQLiteFlowPersistence",
    "compare_flow_states",
    "persist",
]
