"""``compare_flow_states`` as exported by ``crewai.flow.persistence``."""

from __future__ import annotations

from pathlib import Path

from crewai.flow.persistence import (
    FlowStateChange,
    FlowStateDiff,
    SQLiteFlowPersistence,
    compare_flow_states,
)


def test_compares_two_states_from_the_history(tmp_path: Path) -> None:
    persistence = SQLiteFlowPersistence(str(tmp_path / "flows.db"))
    persistence.save_state("flow-a", "begin", {"id": "flow-a", "count": 1})
    persistence.save_state("flow-a", "finish", {"id": "flow-a", "count": 2})
    first, second = persistence.list_state_history("flow-a")

    diff = compare_flow_states(
        persistence.load_state_from_history("flow-a", first.id) or {},
        persistence.load_state_from_history("flow-a", second.id) or {},
    )

    assert diff == FlowStateDiff(
        changes=(FlowStateChange(("count",), "changed", before=1, after=2),)
    )
