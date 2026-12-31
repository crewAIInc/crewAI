"""Test flow state persistence functionality."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
import os
import sqlite3
import threading
from typing import Dict, List

import pytest
from crewai.flow.async_feedback.types import PendingFeedbackContext
from crewai.flow.flow import Flow, FlowState, listen, start
from crewai.flow.persistence import persist, sqlite as sqlite_persistence
from crewai.flow.persistence.sqlite import SQLiteFlowPersistence
from pydantic import BaseModel


class StateStub(FlowState):
    """Test state model with required id field."""

    counter: int = 0
    message: str = ""


@pytest.mark.parametrize("first_save", ["state", "pending_feedback"])
def test_parallel_saves_snapshot_state_after_acquiring_the_lock(
    tmp_path, monkeypatch, first_save
):
    """An earlier writer must not make its stale state the latest row."""
    db_path = str(tmp_path / "parallel.db")
    persistence = SQLiteFlowPersistence(db_path)
    state = StateStub(id="shared-flow", counter=1, message="first")
    earlier_waiting = threading.Event()
    release_earlier = threading.Event()
    real_lock = sqlite_persistence.store_lock

    @contextmanager
    def coordinated_lock(name):
        # Schedule the earlier writer behind the later writer, while still
        # using the real lock and real SQLite transactions for both.
        if threading.current_thread().name.startswith("earlier"):
            earlier_waiting.set()
            assert release_earlier.wait(timeout=10)
        with real_lock(name):
            yield

    monkeypatch.setattr(sqlite_persistence, "store_lock", coordinated_lock)

    context = PendingFeedbackContext(
        flow_id=state.id,
        flow_class="TestFlow",
        method_name="earlier",
        method_output="review this",
        message="Please review",
    )

    def save_earlier():
        if first_save == "pending_feedback":
            persistence.save_pending_feedback(state.id, context, state)
        else:
            persistence.save_state(state.id, "earlier", state)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="earlier") as executor:
        future = executor.submit(save_earlier)
        try:
            assert earlier_waiting.wait(timeout=10)
            state.counter = 2
            state.message = "both methods completed"
            persistence.save_state(state.id, "later", state)
        finally:
            release_earlier.set()
        future.result(timeout=10)

    expected = state.model_dump(mode="json")
    assert persistence.load_state(state.id) == expected
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT method_name, state_json FROM flow_states "
            "WHERE flow_uuid = ? ORDER BY id",
            (state.id,),
        ).fetchall()
    assert [(method, json.loads(snapshot)) for method, snapshot in rows] == [
        ("later", expected),
        ("earlier", expected),
    ]
    if first_save == "pending_feedback":
        pending = persistence.load_pending_feedback(state.id)
        assert pending is not None
        pending_state, pending_context = pending
        assert pending_state == expected
        assert pending_context.method_output == context.method_output


def test_persist_decorator_saves_state(tmp_path, caplog):
    """Test that @persist decorator saves state in SQLite."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class TestFlow(Flow[Dict[str, str]]):
        initial_state = dict()

        @start()
        @persist(persistence)
        def init_step(self):
            self.state["message"] = "Hello, World!"
            self.state["id"] = "test-uuid"  # Ensure we have an ID for persistence

    flow = TestFlow(persistence=persistence)
    flow.kickoff()

    saved_state = persistence.load_state(flow.state["id"])
    assert saved_state is not None
    assert saved_state["message"] == "Hello, World!"


def test_structured_state_persistence(tmp_path):
    """Test persistence with Pydantic model state."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class StructuredFlow(Flow[StateStub]):
        initial_state = StateStub

        @start()
        @persist(persistence)
        def count_up(self):
            self.state.counter += 1
            self.state.message = f"Count is {self.state.counter}"

    flow = StructuredFlow(persistence=persistence)
    flow.kickoff()

    saved_state = persistence.load_state(flow.state.id)
    assert saved_state is not None
    assert saved_state["counter"] == 1
    assert saved_state["message"] == "Count is 1"


def test_flow_state_restoration(tmp_path):
    """Test restoring flow state from persistence with various restoration methods."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class RestorableFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def set_message(self):
            if self.state.message == "":
                self.state.message = "Original message"
            if self.state.counter == 0:
                self.state.counter = 42

    flow1 = RestorableFlow(persistence=persistence)
    flow1.kickoff()
    original_uuid = flow1.state.id

    flow2 = RestorableFlow(persistence=persistence)
    flow2.kickoff(inputs={"id": original_uuid, "counter": 43})

    assert flow2.state.id == original_uuid
    assert flow2.state.message == "Original message"
    assert flow2.state.counter == 43

    flow3 = RestorableFlow(persistence=persistence)
    flow3.kickoff(inputs={"id": original_uuid, "message": "Updated message"})

    assert flow3.state.id == original_uuid
    assert flow3.state.counter == 43
    assert flow3.state.message == "Updated message"


def test_multiple_method_persistence(tmp_path):
    """Test state persistence across multiple method executions."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class MultiStepFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step_1(self):
            if self.state.counter == 1:
                self.state.counter = 99999
                self.state.message = "Step 99999"
            else:
                self.state.counter = 1
                self.state.message = "Step 1"

        @listen(step_1)
        @persist(persistence)
        def step_2(self):
            if self.state.counter == 1:
                self.state.counter = 2
                self.state.message = "Step 2"

    flow = MultiStepFlow(persistence=persistence)
    flow.kickoff()

    flow2 = MultiStepFlow(persistence=persistence)
    flow2.kickoff(inputs={"id": flow.state.id})

    final_state = flow2.state
    assert final_state is not None
    assert final_state.counter == 2
    assert final_state.message == "Step 2"

    class NoPersistenceMultiStepFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step_1(self):
            if self.state.counter == 1:
                self.state.counter = 99999
                self.state.message = "Step 99999"
            else:
                self.state.counter = 1
                self.state.message = "Step 1"

        @listen(step_1)
        def step_2(self):
            if self.state.counter == 1:
                self.state.counter = 2
                self.state.message = "Step 2"

    flow = NoPersistenceMultiStepFlow(persistence=persistence)
    flow.kickoff()

    flow2 = NoPersistenceMultiStepFlow(persistence=persistence)
    flow2.kickoff(inputs={"id": flow.state.id})

    final_state = flow2.state
    assert final_state.counter == 99999
    assert final_state.message == "Step 99999"


def test_persist_decorator_verbose_logging(tmp_path, caplog):
    """Test that @persist decorator's verbose parameter controls logging."""
    # Set logging level to ensure we capture all logs
    caplog.set_level("INFO")

    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class QuietFlow(Flow[Dict[str, str]]):
        initial_state = dict()

        @start()
        @persist(persistence)
        def init_step(self):
            self.state["message"] = "Hello, World!"
            self.state["id"] = "test-uuid-1"

    flow = QuietFlow(persistence=persistence)
    flow.kickoff()
    assert "Saving flow state" not in caplog.text

    caplog.clear()

    class VerboseFlow(Flow[Dict[str, str]]):
        initial_state = dict()

        @start()
        @persist(persistence, verbose=True)
        def init_step(self):
            self.state["message"] = "Hello, World!"
            self.state["id"] = "test-uuid-2"

    flow = VerboseFlow(persistence=persistence)
    flow.kickoff()
    assert "Saving flow state" in caplog.text


def test_persistence_with_base_model(tmp_path):
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class Message(BaseModel):
        role: str
        type: str
        content: str

    class State(FlowState):
        latest_message: Message | None = None
        history: List[Message] = []

    @persist(persistence)
    class BaseModelFlow(Flow[State]):
        initial_state = State(latest_message=None, history=[])

        @start()
        def init_step(self):
            self.state.latest_message = Message(
                role="user", type="text", content="Hello, World!"
            )
            self.state.history.append(self.state.latest_message)

    flow = BaseModelFlow(persistence=persistence)
    flow.kickoff()

    latest_message = flow.state.latest_message
    (message,) = flow.state.history

    assert latest_message is not None
    assert latest_message.role == "user"
    assert latest_message.type == "text"
    assert latest_message.content == "Hello, World!"

    assert len(flow.state.history) == 1
    assert message.role == "user"
    assert message.type == "text"
    assert message.content == "Hello, World!"
    assert isinstance(flow.state, State)


def test_state_instance_gives_each_flow_its_own_id(tmp_path):
    """Regression for #9498: an initial_state instance must not share its id."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    @persist(persistence)
    class InstanceStateFlow(Flow[StateStub]):
        initial_state = StateStub(message="start")

        @start()
        def step(self):
            self.state.counter += 1

    first = InstanceStateFlow(persistence=persistence)
    first.kickoff()
    second = InstanceStateFlow(persistence=persistence)
    second.kickoff()

    assert first.state.id != second.state.id
    assert first.state.message == second.state.message == "start"
    with closing(sqlite3.connect(db_path)) as conn:
        flow_uuids = {row[0] for row in conn.execute("SELECT flow_uuid FROM flow_states")}
    assert flow_uuids == {first.state.id, second.state.id}


def test_state_instance_keeps_explicit_id():
    """An id the user set on the initial_state instance is kept (#9498)."""

    class PinnedStateFlow(Flow[StateStub]):
        initial_state = StateStub(id="pinned-id")

        @start()
        def step(self):
            pass

    assert PinnedStateFlow().state.id == "pinned-id"
    assert PinnedStateFlow().state.id == "pinned-id"


def test_passed_initial_state_instance_keeps_its_id():
    """A state passed to one Flow keeps its id, e.g. to continue a run (#9498)."""

    class ContinueFlow(Flow[StateStub]):
        initial_state = StateStub()

        @start()
        def step(self):
            pass

    previous = StateStub(counter=3)
    flow = ContinueFlow(initial_state=previous)

    assert flow.state.id == previous.id
    assert flow.state.counter == 3


def test_fork_with_restore_from_state_id(tmp_path):
    """Fork: restore_from_state_id hydrates state from source flow_uuid; new run gets a
    fresh state.id; source's history is preserved (the fork's @persist writes go under
    the new state.id, not the source's)."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class ForkableFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow1 = ForkableFlow(persistence=persistence)
    flow1.kickoff()
    source_uuid = flow1.state.id
    assert flow1.state.counter == 1

    # Resume on the same uuid bumps counter to 2 in the SAME flow_uuid history.
    flow1b = ForkableFlow(persistence=persistence)
    flow1b.kickoff(inputs={"id": source_uuid})
    assert flow1b.state.counter == 2
    assert persistence.load_state(source_uuid)["counter"] == 2

    # Fork: hydrate from source, but persist under a fresh state.id.
    flow2 = ForkableFlow(persistence=persistence)
    flow2.kickoff(restore_from_state_id=source_uuid)

    # Fork has a different state.id from the source.
    assert flow2.state.id != source_uuid
    # Hydrated from source's latest snapshot (counter=2), then incremented to 3.
    assert flow2.state.counter == 3

    # Source's history is unchanged after the fork.
    assert persistence.load_state(source_uuid)["counter"] == 2

    # Fork's writes landed under its own state.id.
    assert persistence.load_state(flow2.state.id)["counter"] == 3


def test_fork_with_pinned_state_id(tmp_path):
    """Fork into a pinned state.id (inputs.id supplied alongside restore_from_state_id):
    the new run uses inputs.id as state.id and hydrates from restore_from_state_id."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class PinnableFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow1 = PinnableFlow(persistence=persistence)
    flow1.kickoff()
    source_uuid = flow1.state.id
    assert flow1.state.counter == 1

    pinned_uuid = "pinned-fork-uuid-1234"
    flow2 = PinnableFlow(persistence=persistence)
    flow2.kickoff(
        inputs={"id": pinned_uuid},
        restore_from_state_id=source_uuid,
    )

    # state.id pinned to inputs.id, NOT the source uuid.
    assert flow2.state.id == pinned_uuid
    # Hydrated from source: counter started at 1, step incremented to 2.
    assert flow2.state.counter == 2
    # Source's history is unchanged.
    assert persistence.load_state(source_uuid)["counter"] == 1
    # Fork's writes are under the pinned uuid.
    assert persistence.load_state(pinned_uuid)["counter"] == 2


def test_restore_from_state_id_not_found_silent_fallback(tmp_path):
    """Lookup miss on restore_from_state_id silently falls through to default behavior."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class FallbackFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow = FallbackFlow(persistence=persistence)
    # No source UUID exists — should not raise.
    flow.kickoff(restore_from_state_id="no-such-uuid")

    # Default state path: counter starts at 0 and step increments to 1.
    assert flow.state.counter == 1
    # state.id is the auto-generated one, NOT the missing source.
    assert flow.state.id != "no-such-uuid"


def test_restore_from_state_id_none_is_no_op(tmp_path):
    """restore_from_state_id=None (default) preserves baseline kickoff behavior."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class BaselineFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow = BaselineFlow(persistence=persistence)
    flow.kickoff(restore_from_state_id=None)
    assert flow.state.counter == 1


def test_fork_conflict_with_from_checkpoint_raises():
    """Passing both from_checkpoint and restore_from_state_id raises ValueError, naming
    both parameters."""
    from crewai.state import CheckpointConfig

    class ConflictFlow(Flow[StateStub]):
        @start()
        def step(self):
            pass

    flow = ConflictFlow()
    with pytest.raises(ValueError) as excinfo:
        flow.kickoff(
            from_checkpoint=CheckpointConfig(),
            restore_from_state_id="some-uuid",
        )
    msg = str(excinfo.value)
    assert "from_checkpoint" in msg
    assert "restore_from_state_id" in msg


@pytest.mark.asyncio
async def test_fork_via_kickoff_async(tmp_path):
    """kickoff_async honors restore_from_state_id: hydrates from source, mints fresh
    state.id, persists under the new id, source history preserved."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class AsyncForkableFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow1 = AsyncForkableFlow(persistence=persistence)
    await flow1.kickoff_async()
    source_uuid = flow1.state.id
    assert flow1.state.counter == 1

    flow2 = AsyncForkableFlow(persistence=persistence)
    await flow2.kickoff_async(restore_from_state_id=source_uuid)

    assert flow2.state.id != source_uuid
    assert flow2.state.counter == 2
    assert persistence.load_state(source_uuid)["counter"] == 1
    assert persistence.load_state(flow2.state.id)["counter"] == 2


@pytest.mark.asyncio
async def test_fork_via_akickoff(tmp_path):
    """akickoff is the public async alias and must accept restore_from_state_id with
    the same semantics as kickoff_async."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class AkickoffForkableFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow1 = AkickoffForkableFlow(persistence=persistence)
    await flow1.akickoff()
    source_uuid = flow1.state.id
    assert flow1.state.counter == 1

    flow2 = AkickoffForkableFlow(persistence=persistence)
    await flow2.akickoff(restore_from_state_id=source_uuid)

    assert flow2.state.id != source_uuid
    assert flow2.state.counter == 2
    assert persistence.load_state(source_uuid)["counter"] == 1
    assert persistence.load_state(flow2.state.id)["counter"] == 2


@pytest.mark.asyncio
async def test_akickoff_pinned_fork(tmp_path):
    """akickoff with both inputs.id and restore_from_state_id pins state.id while
    hydrating from the source."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class PinnableAsyncFlow(Flow[StateStub]):
        @start()
        @persist(persistence)
        def step(self):
            self.state.counter += 1

    flow1 = PinnableAsyncFlow(persistence=persistence)
    await flow1.akickoff()
    source_uuid = flow1.state.id

    pinned_uuid = "pinned-akickoff-fork-uuid"
    flow2 = PinnableAsyncFlow(persistence=persistence)
    await flow2.akickoff(
        inputs={"id": pinned_uuid},
        restore_from_state_id=source_uuid,
    )

    assert flow2.state.id == pinned_uuid
    assert flow2.state.counter == 2
    assert persistence.load_state(source_uuid)["counter"] == 1
    assert persistence.load_state(pinned_uuid)["counter"] == 2


@pytest.mark.asyncio
async def test_akickoff_fork_conflict_with_from_checkpoint_raises():
    """akickoff must raise the same conflict ValueError as kickoff/kickoff_async when
    both from_checkpoint and restore_from_state_id are set."""
    from crewai.state import CheckpointConfig

    class AsyncConflictFlow(Flow[StateStub]):
        @start()
        def step(self):
            pass

    flow = AsyncConflictFlow()
    with pytest.raises(ValueError) as excinfo:
        await flow.akickoff(
            from_checkpoint=CheckpointConfig(),
            restore_from_state_id="some-uuid",
        )
    msg = str(excinfo.value)
    assert "from_checkpoint" in msg
    assert "restore_from_state_id" in msg


def test_persist_complex_types_structured_state(tmp_path):
    """Test persisting state with datetime, UUID, and set fields."""
    from datetime import datetime, timezone
    import uuid
    from typing import Any
    from pydantic import Field

    class CustomPayload:
        """Custom un-serializable class for testing."""

        def __str__(self) -> str:
            return "custom_payload_str"

    class ComplexState(FlowState):
        """Structured state with non-primitive types for testing."""

        created_at: datetime = Field(
            default_factory=lambda: datetime.now(timezone.utc)
        )
        user_id: uuid.UUID = Field(default_factory=uuid.uuid4)
        tags: set[str] = Field(default_factory=lambda: {"alpha", "beta"})
        payload: Any = Field(default_factory=CustomPayload)
        counter: int = 0

    db_path = os.path.join(tmp_path, "test_complex_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    class ComplexFlow(Flow[ComplexState]):
        """Flow with structured complex state."""

        initial_state = ComplexState

        @start()
        @persist(persistence)
        def step(self):
            """Step that increments counter."""
            self.state.counter += 1
            return "done"

    flow1 = ComplexFlow(persistence=persistence)
    flow1.kickoff()
    flow1_id = flow1.state.id
    flow1_created_at = flow1.state.created_at
    flow1_user_id = flow1.state.user_id

    saved = persistence.load_state(flow1_id)
    assert saved is not None
    assert saved["counter"] == 1
    assert isinstance(saved["created_at"], str)
    assert isinstance(saved["user_id"], str)
    assert set(saved["tags"]) == {"alpha", "beta"}
    assert saved["payload"] == "custom_payload_str"

    flow2 = ComplexFlow(persistence=persistence)
    flow2.kickoff(inputs={"id": flow1_id})
    assert flow2.state.id == flow1_id
    assert flow2.state.counter == 2
    assert isinstance(flow2.state.created_at, datetime)
    assert flow2.state.created_at == flow1_created_at
    assert isinstance(flow2.state.user_id, uuid.UUID)
    assert flow2.state.user_id == flow1_user_id
    assert isinstance(flow2.state.tags, set)
    assert flow2.state.tags == {"alpha", "beta"}


def test_persist_complex_types_dict_state(tmp_path):
    """Test persisting dictionary state containing datetime, UUID, Decimal, and Path."""
    from datetime import datetime, timezone
    from decimal import Decimal
    from pathlib import Path
    import uuid
    from typing import Any

    db_path = os.path.join(tmp_path, "test_dict_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    now = datetime.now(timezone.utc)
    uid = uuid.uuid4()

    class DictFlow(Flow[Dict[str, Any]]):
        """Flow with dictionary state."""

        initial_state = dict

        @start()
        @persist(persistence)
        def step(self):
            """Step that populates dictionary state."""
            self.state["id"] = "dict-uuid-1"
            self.state["created_at"] = now
            self.state["user_id"] = uid
            self.state["tags"] = {"x", "y"}
            self.state["price"] = Decimal("19.99")
            self.state["file_path"] = Path("/tmp/data.txt")
            self.state["nested"] = {"l1": {"l2": {"l3": {"l4": {"l5": {"l6": "deep_value"}}}}}}
            return "done"

    flow = DictFlow(persistence=persistence)
    flow.kickoff()

    saved = persistence.load_state("dict-uuid-1")
    assert saved is not None
    assert saved["created_at"] == now.isoformat()
    assert saved["user_id"] == str(uid)
    assert set(saved["tags"]) == {"x", "y"}
    assert saved["price"] == "19.99"
    assert saved["file_path"] == "/tmp/data.txt"
    assert saved["nested"]["l1"]["l2"]["l3"]["l4"]["l5"]["l6"] == "deep_value"


def test_save_pending_feedback_complex_types(tmp_path):
    """Test saving and loading pending feedback with complex types in state."""
    from datetime import datetime, timezone
    import uuid
    from crewai.flow.async_feedback.types import PendingFeedbackContext

    db_path = os.path.join(tmp_path, "test_feedback_flows.db")
    persistence = SQLiteFlowPersistence(db_path)

    context = PendingFeedbackContext(
        flow_id="test-feedback-uuid",
        flow_class="test.TestFlow",
        method_name="request_review",
        method_output="draft output",
        message="Please review",
    )
    now = datetime.now(timezone.utc)
    uid = uuid.uuid4()
    state_data = {
        "id": "test-feedback-uuid",
        "timestamp": now,
        "session_id": uid,
        "categories": {"ai", "agents"},
    }

    persistence.save_pending_feedback("test-feedback-uuid", context, state_data)

    result = persistence.load_pending_feedback("test-feedback-uuid")
    assert result is not None
    loaded_state, loaded_context = result
    assert loaded_context.method_name == "request_review"
    assert loaded_state["timestamp"] == now.isoformat()
    assert loaded_state["session_id"] == str(uid)
    assert set(loaded_state["categories"]) == {"ai", "agents"}


def test_persist_from_flow_flow_path_saves_state(tmp_path):
    """The import path AGENTS.md taught for 1.10.0-1.15.28 persists state."""
    from crewai.flow.flow import persist as flow_flow_persist

    persistence = SQLiteFlowPersistence(os.path.join(tmp_path, "test_flows.db"))

    @flow_flow_persist(persistence)
    class ClassPersistedFlow(Flow[StateStub]):
        @start()
        def count_up(self):
            self.state.counter += 1

    flow = ClassPersistedFlow()
    flow.kickoff()

    saved_state = persistence.load_state(flow.state.id)
    assert saved_state is not None
    assert saved_state["counter"] == 1


def _flow_state_row_ids(db_path: str, flow_uuid: str) -> list[int]:
    """Return the flow_states row ids saved for a flow, oldest first."""
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT id FROM flow_states WHERE flow_uuid = ? ORDER BY id",
            (flow_uuid,),
        ).fetchall()
    return [row[0] for row in rows]


def test_load_state_from_history_returns_exact_nested_state(tmp_path):
    """Test that a historical row returns its own stored state, not the latest."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)
    first = {
        "id": "flow-1",
        "step": 1,
        "nested": {"items": [{"name": "a", "tags": ["x", "y"]}], "meta": {"ok": True}},
    }
    persistence.save_state("flow-1", "first_step", first)
    persistence.save_state("flow-1", "second_step", {"id": "flow-1", "step": 2})
    persistence.save_state("flow-1", "third_step", {"id": "flow-1", "step": 3})

    first_row_id = _flow_state_row_ids(db_path, "flow-1")[0]

    assert persistence.load_state_from_history("flow-1", first_row_id) == first


def test_load_state_from_history_returns_none_for_missing_record(tmp_path):
    """Test that a missing row id or an unknown flow UUID returns None."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)
    persistence.save_state("flow-1", "first_step", {"id": "flow-1", "step": 1})

    row_id = _flow_state_row_ids(db_path, "flow-1")[0]

    assert persistence.load_state_from_history("flow-1", row_id + 1) is None
    assert persistence.load_state_from_history("unknown-flow", row_id) is None


def test_load_state_from_history_never_returns_another_flows_row(tmp_path):
    """Test that a row id only resolves under the flow UUID that saved it."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)
    persistence.save_state("flow-a", "step", {"id": "flow-a", "value": "a1"})
    persistence.save_state("flow-b", "step", {"id": "flow-b", "value": "b1"})
    persistence.save_state("flow-a", "step", {"id": "flow-a", "value": "a2"})

    a_ids = _flow_state_row_ids(db_path, "flow-a")
    b_ids = _flow_state_row_ids(db_path, "flow-b")

    assert persistence.load_state_from_history("flow-a", a_ids[0]) == {
        "id": "flow-a",
        "value": "a1",
    }
    assert persistence.load_state_from_history("flow-b", b_ids[0]) == {
        "id": "flow-b",
        "value": "b1",
    }
    assert persistence.load_state_from_history("flow-b", a_ids[0]) is None
    assert persistence.load_state_from_history("flow-a", b_ids[0]) is None


def test_load_state_still_returns_latest_after_history_lookup(tmp_path):
    """Test that looking up an older row leaves load_state on the latest state."""
    db_path = os.path.join(tmp_path, "test_flows.db")
    persistence = SQLiteFlowPersistence(db_path)
    persistence.save_state("flow-1", "first_step", {"id": "flow-1", "step": 1})
    persistence.save_state("flow-1", "second_step", {"id": "flow-1", "step": 2})

    first_row_id = _flow_state_row_ids(db_path, "flow-1")[0]

    assert persistence.load_state_from_history("flow-1", first_row_id) == {
        "id": "flow-1",
        "step": 1,
    }
    assert persistence.load_state("flow-1") == {"id": "flow-1", "step": 2}


def test_assigning_persistence_after_init_does_not_mark_instance_supplied(tmp_path):
    class_db = os.path.join(tmp_path, "class.db")
    other_db = os.path.join(tmp_path, "other.db")
    class_store = SQLiteFlowPersistence(class_db)
    other_store = SQLiteFlowPersistence(other_db)

    @persist(class_store)
    class DecoratedFlow(Flow[StateStub]):
        @start()
        def step(self):
            self.state.counter = 1

    flow = DecoratedFlow()
    assert flow._instance_persistence is False
    flow.persistence = other_store
    assert flow._instance_persistence is False


def test_install_persistence_marks_backend_as_instance_supplied(tmp_path):
    class_db = os.path.join(tmp_path, "class.db")
    installed_db = os.path.join(tmp_path, "installed.db")
    class_store = SQLiteFlowPersistence(class_db)
    installed = SQLiteFlowPersistence(installed_db)

    @persist(class_store)
    class DecoratedFlow(Flow[StateStub]):
        @start()
        def step(self):
            self.state.counter = 1

    flow = DecoratedFlow()
    assert flow._instance_persistence is False
    flow.install_persistence(installed)
    assert flow._instance_persistence is True
    assert flow.persistence is installed


def test_install_persistence_routes_persist_saves_to_installed_backend(tmp_path):
    class_db = os.path.join(tmp_path, "class.db")
    installed_db = os.path.join(tmp_path, "installed.db")
    class_store = SQLiteFlowPersistence(class_db)
    installed = SQLiteFlowPersistence(installed_db)

    @persist(class_store)
    class DecoratedFlow(Flow[StateStub]):
        @start()
        def step(self):
            self.state.counter = 7
            self.state.message = "via-installed"

    flow = DecoratedFlow()
    flow.install_persistence(installed)
    flow.kickoff()

    assert class_store.load_state(flow.state.id) is None
    saved = installed.load_state(flow.state.id)
    assert saved is not None
    assert saved["counter"] == 7
    assert saved["message"] == "via-installed"


def test_class_persist_saves_state_after_inherited_methods(tmp_path):
    """A @persist subclass runs and saves the base class's flow methods."""
    persistence = SQLiteFlowPersistence(os.path.join(tmp_path, "inherited.db"))

    class BaseFlow(Flow[StateStub]):
        @start()
        def begin(self):
            self.state.counter += 1

        @listen(begin)
        def finish(self):
            self.state.message = "done"

    @persist(persistence)
    class ChildFlow(BaseFlow):
        pass

    flow = ChildFlow()
    flow.kickoff()

    saved_state = persistence.load_state(flow.state.id)
    assert saved_state is not None
    assert saved_state["counter"] == 1
    assert saved_state["message"] == "done"


def test_class_persist_saves_reply_from_inherited_conversational_handler(tmp_path):
    """An inherited @listen handler's reply is stored for a @persist subclass."""
    from crewai.flow import ConversationState

    persistence = SQLiteFlowPersistence(os.path.join(tmp_path, "chat.db"))

    class BaseChat(Flow[ConversationState]):
        conversational = True

        def route_turn(self, context):
            return "reply"

        @listen("reply")
        def handle_reply(self) -> str:
            return f"echo: {self.state.current_user_message}"

    @persist(persistence)
    class ChildChat(BaseChat):
        pass

    assert ChildChat().handle_turn("hi", session_id="s1") == "echo: hi"

    saved_state = persistence.load_state("s1")
    assert saved_state is not None
    assert [m["content"] for m in saved_state["messages"]] == ["hi", "echo: hi"]
