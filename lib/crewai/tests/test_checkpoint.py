"""Tests for CheckpointConfig, checkpoint listener, pruning, and forking."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import closing
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from crewai.agent.core import Agent
from crewai.agent.planning_config import PlanningConfig
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.crew import Crew
from crewai.llm import LLM
from crewai.llms.base_llm import BaseLLM
from crewai.flow.flow import _INITIAL_STATE_CLASS_MARKER, Flow, listen, start
from crewai.state.checkpoint_config import DEFAULT_CHECKPOINT_EVENTS, CheckpointConfig
from crewai.state.checkpoint_listener import (
    _find_checkpoint,
    _resolve,
    _SENTINEL,
)
from crewai.state.provider.json_provider import JsonProvider
from crewai.state.provider.sqlite_provider import SqliteProvider
from crewai.state.runtime import RuntimeState
from crewai.task import Task
from crewai.tools.base_tool import BaseTool, tool




class TestResolve:
    def test_none_returns_none(self) -> None:
        assert _resolve(None) is None

    def test_false_returns_sentinel(self) -> None:
        assert _resolve(False) is _SENTINEL

    def test_true_returns_config(self) -> None:
        result = _resolve(True)
        assert isinstance(result, CheckpointConfig)
        assert result.location == "./.checkpoints"

    def test_config_returns_config(self) -> None:
        cfg = CheckpointConfig(location="/tmp/cp")
        assert _resolve(cfg) is cfg




class TestFindCheckpoint:
    def _make_agent(self, checkpoint: Any = None) -> Agent:
        return Agent(role="r", goal="g", backstory="b", checkpoint=checkpoint)

    def _make_crew(
        self, agents: list[Agent], checkpoint: Any = None
    ) -> Crew:
        crew = Crew(agents=agents, tasks=[], checkpoint=checkpoint)
        for a in agents:
            a.crew = crew
        return crew

    def test_crew_true(self) -> None:
        a = self._make_agent()
        self._make_crew([a], checkpoint=True)
        cfg = _find_checkpoint(a)
        assert isinstance(cfg, CheckpointConfig)

    def test_crew_true_agent_false_opts_out(self) -> None:
        a = self._make_agent(checkpoint=False)
        self._make_crew([a], checkpoint=True)
        assert _find_checkpoint(a) is None

    def test_crew_none_agent_none(self) -> None:
        a = self._make_agent()
        self._make_crew([a])
        assert _find_checkpoint(a) is None

    def test_agent_config_overrides_crew(self) -> None:
        a = self._make_agent(
            checkpoint=CheckpointConfig(location="/agent_cp")
        )
        self._make_crew([a], checkpoint=True)
        cfg = _find_checkpoint(a)
        assert isinstance(cfg, CheckpointConfig)
        assert cfg.location == "/agent_cp"

    def test_task_inherits_from_crew(self) -> None:
        a = self._make_agent()
        self._make_crew([a], checkpoint=True)
        task = Task(description="d", expected_output="e", agent=a)
        cfg = _find_checkpoint(task)
        assert isinstance(cfg, CheckpointConfig)

    def test_task_agent_false_blocks(self) -> None:
        a = self._make_agent(checkpoint=False)
        self._make_crew([a], checkpoint=True)
        task = Task(description="d", expected_output="e", agent=a)
        assert _find_checkpoint(task) is None

    def test_flow_direct(self) -> None:
        flow = Flow(checkpoint=True)
        cfg = _find_checkpoint(flow)
        assert isinstance(cfg, CheckpointConfig)

    def test_flow_none(self) -> None:
        flow = Flow()
        assert _find_checkpoint(flow) is None

    def test_unknown_source(self) -> None:
        assert _find_checkpoint("random") is None




class TestPrune:
    @pytest.mark.parametrize(
        ("directory", "branch"),
        [("checkpoints[1]", "main"), ("checkpoints", "run[1]"), ("checkpoints", "fork/run[1]")],
    )
    @pytest.mark.parametrize("max_keep", [0, 1])
    def test_prune_treats_directory_and_branch_as_literal_paths(
        self, tmp_path: Path, directory: str, branch: str, max_keep: int
    ) -> None:
        provider = JsonProvider()
        location = str(tmp_path / directory)
        paths = []
        for i in range(2):
            path = Path(provider.checkpoint("{}", location, branch=branch))
            os.utime(path, (i + 1, i + 1))
            paths.append(path)
        # As a glob pattern, "[1]" matches "1", so this path must not be pruned
        other_path = Path(
            provider.checkpoint(
                "{}",
                str(tmp_path / directory.replace("[1]", "1")),
                branch=branch.replace("[1]", "1"),
            )
        )

        assert provider.prune(location, max_keep=max_keep, branch=branch) == 2 - max_keep
        assert [path for path in paths if path.exists()] == (paths[-1:] if max_keep else [])
        assert other_path.exists()

    def test_prune_keeps_newest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            branch_dir = os.path.join(d, "main")
            os.makedirs(branch_dir)
            for i in range(5):
                path = os.path.join(branch_dir, f"cp_{i}.json")
                with open(path, "w") as f:
                    f.write("{}")
                # Ensure distinct mtime
                time.sleep(0.01)

            JsonProvider().prune(d, max_keep=2, branch="main")
            remaining = os.listdir(branch_dir)
            assert len(remaining) == 2
            assert "cp_3.json" in remaining
            assert "cp_4.json" in remaining

    def test_prune_zero_removes_all(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            branch_dir = os.path.join(d, "main")
            os.makedirs(branch_dir)
            for i in range(3):
                with open(os.path.join(branch_dir, f"cp_{i}.json"), "w") as f:
                    f.write("{}")

            JsonProvider().prune(d, max_keep=0, branch="main")
            assert os.listdir(branch_dir) == []

    def test_prune_more_than_existing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            branch_dir = os.path.join(d, "main")
            os.makedirs(branch_dir)
            with open(os.path.join(branch_dir, "cp.json"), "w") as f:
                f.write("{}")

            JsonProvider().prune(d, max_keep=10, branch="main")
            assert len(os.listdir(branch_dir)) == 1




class TestCheckpointConfig:
    def test_defaults(self) -> None:
        cfg = CheckpointConfig()
        assert cfg.location == "./.checkpoints"
        assert cfg.on_events == [
            "task_completed",
            "method_execution_finished",
            "conversation_turn_completed",
        ]
        assert cfg.max_checkpoints is None
        assert not cfg.trigger_all

    def test_trigger_all(self) -> None:
        cfg = CheckpointConfig(on_events=["*"])
        assert cfg.trigger_all

    def test_restore_from_field(self) -> None:
        cfg = CheckpointConfig(restore_from="/path/to/checkpoint.json")
        assert cfg.restore_from == "/path/to/checkpoint.json"

    def test_restore_from_default_none(self) -> None:
        cfg = CheckpointConfig()
        assert cfg.restore_from is None

    def test_trigger_events(self) -> None:
        cfg = CheckpointConfig(
            on_events=["task_completed", "crew_kickoff_completed"]
        )
        assert cfg.trigger_events == {"task_completed", "crew_kickoff_completed"}




class TestRuntimeStateLineage:
    def _make_state(self) -> RuntimeState:
        from crewai import Agent, Crew

        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        crew = Crew(agents=[agent], tasks=[], verbose=False)
        return RuntimeState(root=[crew])

    def test_default_lineage_fields(self) -> None:
        state = self._make_state()
        assert state._checkpoint_id is None
        assert state._parent_id is None
        assert state._branch == "main"

    def test_serialize_includes_version(self) -> None:
        from crewai_core.version import get_crewai_version

        state = self._make_state()
        dumped = json.loads(state.model_dump_json())
        assert dumped["crewai_version"] == get_crewai_version()

    def test_deserialize_migrates_on_version_mismatch(self, caplog: Any) -> None:
        import logging

        state = self._make_state()
        raw = state.model_dump_json()
        data = json.loads(raw)
        data["crewai_version"] = "0.1.0"
        with caplog.at_level(logging.DEBUG):
            RuntimeState.model_validate_json(
                json.dumps(data), context={"from_checkpoint": True}
            )
        assert "Migrating checkpoint from crewAI 0.1.0" in caplog.text

    def test_deserialize_warns_on_missing_version(self, caplog: Any) -> None:
        import logging

        state = self._make_state()
        raw = state.model_dump_json()
        data = json.loads(raw)
        data.pop("crewai_version", None)
        with caplog.at_level(logging.WARNING):
            RuntimeState.model_validate_json(
                json.dumps(data), context={"from_checkpoint": True}
            )
        assert "treating as 0.0.0" in caplog.text

    def test_serialize_includes_lineage(self) -> None:
        state = self._make_state()
        state._parent_id = "parent456"
        state._branch = "experiment"
        dumped = json.loads(state.model_dump_json())
        assert dumped["parent_id"] == "parent456"
        assert dumped["branch"] == "experiment"
        assert "checkpoint_id" not in dumped

    def test_deserialize_restores_lineage(self) -> None:
        state = self._make_state()
        state._parent_id = "parent456"
        state._branch = "experiment"
        raw = state.model_dump_json()
        restored = RuntimeState.model_validate_json(
            raw, context={"from_checkpoint": True}
        )
        assert restored._parent_id == "parent456"
        assert restored._branch == "experiment"

    def test_deserialize_defaults_missing_lineage(self) -> None:
        state = self._make_state()
        raw = state.model_dump_json()
        data = json.loads(raw)
        data.pop("parent_id", None)
        data.pop("branch", None)
        restored = RuntimeState.model_validate_json(
            json.dumps(data), context={"from_checkpoint": True}
        )
        assert restored._parent_id is None
        assert restored._branch == "main"

    def test_from_checkpoint_sets_checkpoint_id(self) -> None:
        """from_checkpoint sets _checkpoint_id from the location, not the blob."""
        state = self._make_state()
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            written_id = state._checkpoint_id

            cfg = CheckpointConfig(restore_from=loc)
            restored = RuntimeState.from_checkpoint(
                cfg, context={"from_checkpoint": True}
            )
            assert restored._checkpoint_id == written_id
            assert restored._parent_id == written_id

    def test_fork_sets_branch(self) -> None:
        state = self._make_state()
        state._checkpoint_id = "abc12345"
        state._parent_id = "abc12345"
        state.fork("my-experiment")
        assert state._branch == "my-experiment"
        assert state._parent_id == "abc12345"

    def test_fork_auto_branch(self) -> None:
        state = self._make_state()
        state._checkpoint_id = "20260409T120000_abc12345"
        state.fork()
        assert state._branch.startswith("fork/20260409T120000_abc12345_")
        assert len(state._branch) == len("fork/20260409T120000_abc12345_") + 6

    def test_fork_no_checkpoint_id_unique(self) -> None:
        state = self._make_state()
        state.fork()
        assert state._branch.startswith("fork/")
        assert len(state._branch) == len("fork/") + 8
        # Two forks without checkpoint_id produce different branches
        first = state._branch
        state.fork()
        assert state._branch != first


class TestFlowInitialStateSerialization:
    """Regression tests for checkpoint serialization of ``Flow.initial_state``."""

    def test_class_ref_serializes_as_schema(self) -> None:
        class MyState(BaseModel):
            id: str = "x"
            foo: str = "bar"

        flow = Flow(initial_state=MyState)
        state = RuntimeState(root=[flow])
        dumped = json.loads(state.model_dump_json())
        entity = dumped["entities"][0]
        wrapped = entity["initial_state"]
        assert isinstance(wrapped, dict)
        assert _INITIAL_STATE_CLASS_MARKER in wrapped
        assert wrapped[_INITIAL_STATE_CLASS_MARKER].get("title") == "MyState"

    def test_class_ref_round_trips_to_basemodel_subclass(self) -> None:
        class MyState(BaseModel):
            id: str = "x"
            foo: str = "bar"

        flow = Flow(initial_state=MyState)
        raw = RuntimeState(root=[flow]).model_dump_json()
        restored = RuntimeState.model_validate_json(
            raw, context={"from_checkpoint": True}
        )
        rehydrated = restored.root[0].initial_state
        assert isinstance(rehydrated, type)
        assert issubclass(rehydrated, BaseModel)
        assert set(rehydrated.model_fields.keys()) == {"id", "foo"}

    def test_instance_serializes_as_values(self) -> None:
        class MyState(BaseModel):
            id: str = "x"
            foo: str = "bar"

        flow = Flow(initial_state=MyState(foo="baz"))
        state = RuntimeState(root=[flow])
        dumped = json.loads(state.model_dump_json())
        entity = dumped["entities"][0]
        assert entity["initial_state"] == {"id": "x", "foo": "baz"}

    def test_dict_passthrough(self) -> None:
        flow = Flow(initial_state={"id": "x", "foo": "bar"})
        state = RuntimeState(root=[flow])
        dumped = json.loads(state.model_dump_json())
        entity = dumped["entities"][0]
        assert entity["initial_state"] == {"id": "x", "foo": "bar"}

    def test_dict_round_trips_as_dict(self) -> None:
        flow = Flow(initial_state={"id": "x", "foo": "bar"})
        raw = RuntimeState(root=[flow]).model_dump_json()
        restored = RuntimeState.model_validate_json(
            raw, context={"from_checkpoint": True}
        )
        assert restored.root[0].initial_state == {"id": "x", "foo": "bar"}




class TestJsonProviderFork:
    def test_checkpoint_writes_to_branch_subdir(self) -> None:
        provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            path = provider.checkpoint("{}", d, branch="main")
            assert "/main/" in path
            assert path.endswith(".json")
            assert os.path.isfile(path)

    def test_checkpoint_uses_utf8_for_non_ascii_json(self) -> None:
        provider = JsonProvider()
        data = '{"message": "olá niño"}'
        with tempfile.TemporaryDirectory() as d:
            path = provider.checkpoint(data, d, branch="main")

            assert Path(path).read_bytes() == data.encode("utf-8")
            assert provider.from_checkpoint(path) == data

    @pytest.mark.asyncio
    async def test_acheckpoint_uses_utf8_for_non_ascii_json(self) -> None:
        provider = JsonProvider()
        data = '{"message": "olá niño"}'
        with tempfile.TemporaryDirectory() as d:
            path = await provider.acheckpoint(data, d, branch="main")

            assert Path(path).read_bytes() == data.encode("utf-8")
            assert await provider.afrom_checkpoint(path) == data

    @pytest.mark.asyncio
    async def test_acheckpoint_writes_branch_and_parent(self, tmp_path: Path) -> None:
        path = await JsonProvider().acheckpoint(
            "{}", str(tmp_path), parent_id="p1", branch="exp"
        )

        assert Path(path).parent == tmp_path / "exp"
        assert path.endswith("_p-p1.json")

    @pytest.mark.asyncio
    async def test_acheckpoint_rejects_branch_traversal(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="escapes checkpoint directory"):
            await JsonProvider().acheckpoint(
                "{}", str(tmp_path / "cp"), branch="../../etc"
            )

        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_afrom_checkpoint_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="gone.json"):
            await JsonProvider().afrom_checkpoint(str(tmp_path / "gone.json"))

    def test_checkpoint_fork_branch_subdir(self) -> None:
        provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            path = provider.checkpoint("{}", d, branch="fork/exp1")
            assert "/fork/exp1/" in path
            assert os.path.isfile(path)

    def test_prune_branch_aware(self) -> None:
        provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            for _ in range(3):
                provider.checkpoint("{}", d, branch="main")
                time.sleep(0.01)
            for _ in range(2):
                provider.checkpoint("{}", d, branch="fork/a")
                time.sleep(0.01)

            # Prune main to 1
            provider.prune(d, max_keep=1, branch="main")

            main_dir = os.path.join(d, "main")
            fork_dir = os.path.join(d, "fork", "a")
            assert len(os.listdir(main_dir)) == 1
            assert len(os.listdir(fork_dir)) == 2

    def test_extract_id(self) -> None:
        provider = JsonProvider()
        assert provider.extract_id("/dir/main/20260409T120000_abc12345_p-none.json") == "20260409T120000_abc12345"
        assert provider.extract_id("/dir/main/20260409T120000_abc12345_p-20260409T115900_def67890.json") == "20260409T120000_abc12345"

    def test_branch_traversal_rejected(self) -> None:
        provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(ValueError, match="escapes checkpoint directory"):
                provider.checkpoint("{}", d, branch="../../etc")
            with pytest.raises(ValueError, match="escapes checkpoint directory"):
                provider.prune(d, max_keep=1, branch="../../etc")

    def test_branch_cannot_be_the_checkpoint_directory_itself(
        self, tmp_path: Path
    ) -> None:
        unrelated = tmp_path / "settings.json"
        unrelated.write_text("{}")

        with pytest.raises(ValueError, match="escapes checkpoint directory"):
            JsonProvider().prune(str(tmp_path), max_keep=0, branch=".")

        assert unrelated.exists()

    def test_filename_encodes_parent_id(self) -> None:
        provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            # First checkpoint — no parent
            path1 = provider.checkpoint("{}", d, branch="main")
            assert "_p-none.json" in path1

            # Second checkpoint — with parent
            id1 = provider.extract_id(path1)
            path2 = provider.checkpoint("{}", d, parent_id=id1, branch="main")
            assert f"_p-{id1}.json" in path2

    def test_checkpoint_chaining(self) -> None:
        """RuntimeState.checkpoint() chains parent_id after each write."""
        state = self._make_state()
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            state.checkpoint(d)
            id1 = state._checkpoint_id
            assert id1 is not None
            assert state._parent_id == id1

            loc2 = state.checkpoint(d)
            id2 = state._checkpoint_id
            assert id2 is not None
            assert id2 != id1
            assert state._parent_id == id2

            with open(loc2) as f:
                data2 = json.loads(f.read())
            assert data2["parent_id"] == id1

    @pytest.mark.asyncio
    async def test_acheckpoint_chaining(self) -> None:
        """Async checkpoint path chains lineage identically to sync."""
        state = self._make_state()
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            await state.acheckpoint(d)
            id1 = state._checkpoint_id
            assert id1 is not None

            loc2 = await state.acheckpoint(d)
            id2 = state._checkpoint_id
            assert id2 != id1
            assert state._parent_id == id2

            with open(loc2) as f:
                data2 = json.loads(f.read())
            assert data2["parent_id"] == id1

    def _make_state(self) -> RuntimeState:
        from crewai import Agent, Crew

        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        crew = Crew(agents=[agent], tasks=[], verbose=False)
        return RuntimeState(root=[crew])




class TestSqliteProviderFork:
    def test_checkpoint_stores_branch_and_parent(self) -> None:
        provider = SqliteProvider()
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "cp.db")
            loc = provider.checkpoint("{}", db, parent_id="p1", branch="exp")
            cid = provider.extract_id(loc)

            with closing(sqlite3.connect(db)) as conn:
                row = conn.execute(
                    "SELECT parent_id, branch FROM checkpoints WHERE id = ?",
                    (cid,),
                ).fetchone()
            assert row == ("p1", "exp")

    def test_prune_branch_aware(self) -> None:
        provider = SqliteProvider()
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "cp.db")
            for _ in range(3):
                provider.checkpoint("{}", db, branch="main")
            for _ in range(2):
                provider.checkpoint("{}", db, branch="fork/a")

            provider.prune(db, max_keep=1, branch="main")

            with closing(sqlite3.connect(db)) as conn:
                main_count = conn.execute(
                    "SELECT COUNT(*) FROM checkpoints WHERE branch = 'main'"
                ).fetchone()[0]
                fork_count = conn.execute(
                    "SELECT COUNT(*) FROM checkpoints WHERE branch = 'fork/a'"
                ).fetchone()[0]
            assert main_count == 1
            assert fork_count == 2

    def test_extract_id(self) -> None:
        provider = SqliteProvider()
        assert provider.extract_id("/path/to/db#abc123") == "abc123"

    def test_checkpoint_chaining_sqlite(self) -> None:
        state = self._make_state()
        state._provider = SqliteProvider()
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "cp.db")
            state.checkpoint(db)
            id1 = state._checkpoint_id

            state.checkpoint(db)
            id2 = state._checkpoint_id
            assert id2 != id1

            with closing(sqlite3.connect(db)) as conn:
                row = conn.execute(
                    "SELECT parent_id FROM checkpoints WHERE id = ?", (id2,)
                ).fetchone()
            assert row[0] == id1

    @pytest.mark.asyncio
    async def test_acheckpoint_stores_branch_and_parent(self, tmp_path: Path) -> None:
        provider = SqliteProvider()
        db = str(tmp_path / "cp.db")

        loc = await provider.acheckpoint(
            '{"message": "olá"}', db, parent_id="p1", branch="exp"
        )

        with closing(sqlite3.connect(db)) as conn:
            row = conn.execute(
                "SELECT parent_id, branch FROM checkpoints WHERE id = ?",
                (provider.extract_id(loc),),
            ).fetchone()
        assert row == ("p1", "exp")
        assert json.loads(await provider.afrom_checkpoint(loc)) == {"message": "olá"}
        assert json.loads(provider.from_checkpoint(loc)) == {"message": "olá"}

    @pytest.mark.asyncio
    async def test_afrom_checkpoint_unknown_id_raises(self, tmp_path: Path) -> None:
        provider = SqliteProvider()
        db = str(tmp_path / "cp.db")
        await provider.acheckpoint("{}", db)

        with pytest.raises(ValueError, match="Checkpoint not found: missing-id"):
            await provider.afrom_checkpoint(f"{db}#missing-id")

    def _make_state(self) -> RuntimeState:
        from crewai import Agent, Crew

        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        crew = Crew(agents=[agent], tasks=[], verbose=False)
        return RuntimeState(root=[crew])


@pytest.mark.parametrize(
    ("provider", "blocking_call", "real_call"),
    [
        (JsonProvider(), "crewai.state.provider.json_provider.os.replace", os.replace),
        (
            SqliteProvider(),
            "crewai.state.provider.sqlite_provider.sqlite3.connect",
            sqlite3.connect,
        ),
    ],
    ids=["json", "sqlite"],
)
@pytest.mark.asyncio
async def test_async_checkpoint_leaves_the_event_loop_free(
    provider: JsonProvider | SqliteProvider,
    blocking_call: str,
    real_call: Any,
    tmp_path: Path,
) -> None:
    released = threading.Event()

    def held(*args: Any, **kwargs: Any) -> Any:
        assert released.wait(timeout=10), "the write blocked the event loop"
        return real_call(*args, **kwargs)

    with patch(blocking_call, side_effect=held):
        write = asyncio.create_task(provider.acheckpoint("{}", str(tmp_path / "cp")))
        await asyncio.sleep(0)
        released.set()
        location = await write

    assert await provider.afrom_checkpoint(location) == "{}"


@pytest.mark.parametrize(
    "provider", [JsonProvider(), SqliteProvider()], ids=["json", "sqlite"]
)
@pytest.mark.asyncio
async def test_async_restore_reads_the_checkpoint(
    provider: JsonProvider | SqliteProvider, tmp_path: Path
) -> None:
    state = RuntimeState(root=[])
    state._provider = provider
    loc = await state.acheckpoint(str(tmp_path / "cp"))

    restored = await RuntimeState.afrom_checkpoint(CheckpointConfig(restore_from=loc))

    assert isinstance(restored._provider, type(provider))
    assert restored._checkpoint_id == state._checkpoint_id


def test_async_checkpoints_work_without_aiofiles_or_aiosqlite(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import asyncio, json, sys
                sys.modules['aiofiles'] = sys.modules['aiosqlite'] = None
                from crewai.state.provider.json_provider import JsonProvider
                from crewai.state.provider.sqlite_provider import SqliteProvider

                async def round_trip(provider, location):
                    saved = await provider.acheckpoint('{"a": 1}', location)
                    return json.loads(await provider.afrom_checkpoint(saved))

                print(asyncio.run(round_trip(JsonProvider(), sys.argv[1] + "/json")))
                print(asyncio.run(round_trip(SqliteProvider(), sys.argv[1] + "/cp.db")))
                """
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-2:] == ["{'a': 1}"] * 2


class TestKickoffFromCheckpoint:
    def test_crew_kickoff_delegates_to_from_checkpoint(self) -> None:
        mock_restored = MagicMock(spec=Crew)
        mock_restored.kickoff.return_value = "result"

        cfg = CheckpointConfig(restore_from="/path/to/cp.json")
        with patch.object(Crew, "from_checkpoint", return_value=mock_restored):
            agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
            crew = Crew(agents=[agent], tasks=[], verbose=False)
            result = crew.kickoff(inputs={"k": "v"}, from_checkpoint=cfg)

        mock_restored.kickoff.assert_called_once_with(
            inputs={"k": "v"}, input_files=None
        )
        assert mock_restored.checkpoint.restore_from is None
        assert result == "result"

    def test_crew_kickoff_config_only_sets_checkpoint(self) -> None:
        cfg = CheckpointConfig(on_events=["task_completed"])
        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        crew = Crew(agents=[agent], tasks=[], verbose=False)
        assert crew.checkpoint is None
        with patch("crewai.crew.get_env_context"), \
             patch("crewai.crew.prepare_kickoff", side_effect=RuntimeError("stop")):
            with pytest.raises(RuntimeError, match="stop"):
                crew.kickoff(from_checkpoint=cfg)
        assert isinstance(crew.checkpoint, CheckpointConfig)
        assert crew.checkpoint.on_events == ["task_completed"]

    def test_agent_kickoff_delegates_to_from_checkpoint(self) -> None:
        mock_restored = MagicMock(spec=Agent)
        mock_restored.kickoff.return_value = "agent_result"

        cfg = CheckpointConfig(restore_from="/path/to/agent_cp.json")
        with patch.object(Agent, "from_checkpoint", return_value=mock_restored):
            agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
            result = agent.kickoff(messages="hello", from_checkpoint=cfg)

        mock_restored.kickoff.assert_called_once_with(
            messages="hello", response_format=None, input_files=None, artifact=None
        )
        assert mock_restored.checkpoint.restore_from is None
        assert result == "agent_result"

    def test_agent_kickoff_config_only_sets_checkpoint(self) -> None:
        cfg = CheckpointConfig(on_events=["lite_agent_execution_completed"])
        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        assert agent.checkpoint is None
        with patch.object(Agent, "_prepare_kickoff", side_effect=RuntimeError("stop")):
            with pytest.raises(RuntimeError, match="stop"):
                agent.kickoff(messages="hello", from_checkpoint=cfg)
        assert isinstance(agent.checkpoint, CheckpointConfig)
        assert agent.checkpoint.on_events == ["lite_agent_execution_completed"]

    def test_flow_kickoff_delegates_to_from_checkpoint(self) -> None:
        mock_restored = MagicMock(spec=Flow)
        mock_restored.kickoff.return_value = "flow_result"

        cfg = CheckpointConfig(restore_from="/path/to/flow_cp.json")
        with patch.object(Flow, "from_checkpoint", return_value=mock_restored):
            flow = Flow()
            result = flow.kickoff(from_checkpoint=cfg)

        mock_restored.kickoff.assert_called_once_with(
            inputs=None, input_files=None
        )
        assert mock_restored.checkpoint.restore_from is None
        assert result == "flow_result"




class TestLegacyMethodOutputsRestore:
    def test_restore_wraps_legacy_plain_value_outputs(self) -> None:
        flow = Flow()
        flow._method_outputs = ["first", "second"]
        state = RuntimeState(root=[flow])
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            cfg = CheckpointConfig(restore_from=loc)
            restored = Flow.from_checkpoint(cfg)

        assert restored.method_outputs == ["first", "second"]

    def test_restore_legacy_outputs_evaluates_expressions(self) -> None:
        from crewai.flow.expressions import Expression

        flow = Flow()
        flow._method_outputs = ["legacy"]
        state = RuntimeState(root=[flow])
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            cfg = CheckpointConfig(restore_from=loc)
            restored = Flow.from_checkpoint(cfg)

        context = Expression._flow_context(restored)
        assert context["outputs"] == {"": "legacy"}

    def test_raw_legacy_outputs_property_remains_readable(self) -> None:
        flow = Flow()
        flow._method_outputs = ["legacy"]

        assert flow.method_outputs == ["legacy"]


class TestAgentCheckpoint:
    def _make_agent_state(self) -> RuntimeState:
        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        return RuntimeState(root=[agent])

    def test_agent_from_checkpoint_sets_runtime_state(self) -> None:
        state = self._make_agent_state()
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            cfg = CheckpointConfig(restore_from=loc)

            from crewai.events.event_bus import crewai_event_bus

            crewai_event_bus._runtime_state = None
            Agent.from_checkpoint(cfg)
            assert crewai_event_bus._runtime_state is not None

    def test_agent_fork_sets_branch(self) -> None:
        state = self._make_agent_state()
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            cfg = CheckpointConfig(restore_from=loc)

            from crewai.events.event_bus import crewai_event_bus

            Agent.fork(cfg, branch="agent-experiment")
            rt = crewai_event_bus._runtime_state
            assert rt is not None
            assert rt._branch == "agent-experiment"

    def test_agent_fork_auto_branch(self) -> None:
        state = self._make_agent_state()
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            cfg = CheckpointConfig(restore_from=loc)

            from crewai.events.event_bus import crewai_event_bus

            Agent.fork(cfg)
            rt = crewai_event_bus._runtime_state
            assert rt is not None
            assert rt._branch.startswith("fork/")

    def test_sync_checkpoint_fields_agent(self) -> None:
        from crewai.state.runtime import _sync_checkpoint_fields

        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        agent._kickoff_event_id = "evt-123"
        _sync_checkpoint_fields(agent)
        assert agent.checkpoint_kickoff_event_id == "evt-123"

    def test_agent_restore_kickoff_event_id(self) -> None:
        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini")
        agent._kickoff_event_id = "evt-456"
        state = RuntimeState(root=[agent])
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            from crewai.state.runtime import _prepare_entities

            _prepare_entities(state.root)
            loc = state.checkpoint(d)
            cfg = CheckpointConfig(restore_from=loc)
            restored = Agent.from_checkpoint(cfg)
            assert restored._kickoff_event_id == "evt-456"


class _FinalAnswerLLM(BaseLLM):
    """Stub LLM that always returns a final answer without any API calls."""

    def __init__(self) -> None:
        super().__init__(model="stub")

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ):
        return "Final Answer: done."

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096

    async def acall(self, *args, **kwargs):
        raise NotImplementedError


class TestCheckpointReusedExecutor:
    """Checkpoint serialization stamps every live Flow's completed methods.

    The agent executor is a Flow reused across a crew's tasks, so the stamp
    must not be read back as a restore signal on the next task — otherwise the
    second task replays as a resume and never reaches a final answer.
    """

    def test_second_task_runs_with_checkpointing_enabled(self) -> None:
        agent = Agent(role="r", goal="g", backstory="b", llm=_FinalAnswerLLM())
        task1 = Task(description="first", expected_output="x", agent=agent)
        task2 = Task(description="second", expected_output="y", agent=agent)
        with tempfile.TemporaryDirectory() as d:
            crew = Crew(
                agents=[agent],
                tasks=[task1, task2],
                verbose=False,
                checkpoint=CheckpointConfig(
                    location=d,
                    on_events=["task_started", "task_completed"],
                ),
            )
            result = crew.kickoff()

        assert len(result.tasks_output) == 2
        assert result.tasks_output[1].raw


class TestCustomLLMCheckpointRestore:
    """A custom BaseLLM subclass serializes with the inherited llm_type "base".

    Restoring it must not try to instantiate the abstract BaseLLM; it is rebuilt
    as a concrete LLM from the saved config instead.
    """

    def test_restore_does_not_instantiate_abstract_base_llm(self) -> None:
        agent = Agent(role="r", goal="g", backstory="b", llm=_FinalAnswerLLM())
        task = Task(description="d", expected_output="e", agent=agent)
        crew = Crew(agents=[agent], tasks=[task], verbose=False)

        raw = RuntimeState(root=[crew]).model_dump_json()
        restored = RuntimeState.model_validate_json(
            raw, context={"from_checkpoint": True}
        )

        llm = restored.root[0].agents[0].llm
        assert isinstance(llm, BaseLLM)
        assert not inspect.isabstract(type(llm))
        assert llm.model == "stub"


class TestMemoryModelRestore:
    """The model a memory analyzes with comes back as a model, not as its settings."""

    @pytest.fixture(autouse=True)
    def key_in_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "key-in-env")

    @staticmethod
    def _restore(tmp_path: Path, memory: Any) -> Crew:
        llm = LLM(model="openai/gpt-6-luna")
        agent = Agent(role="r", goal="g", backstory="b", llm=llm, memory=memory)
        task = Task(description="d", expected_output="e", agent=agent)
        state = RuntimeState(root=[Crew(agents=[agent], tasks=[task])])
        location = state.checkpoint(str(tmp_path))
        return Crew.from_checkpoint(CheckpointConfig(restore_from=location))

    @pytest.mark.parametrize("key", [None, "key-in-code"])
    def test_a_memory_gets_its_model_back_with_its_settings(
        self, tmp_path: Path, key: str | None
    ) -> None:
        from crewai.memory.unified_memory import Memory

        llm = LLM(
            model="openai/gpt-6-luna",
            api_key=key,
            timeout=9,
            default_headers={"X-Team": "a"},
        )

        memory = self._restore(tmp_path, Memory(llm=llm)).agents[0].memory

        assert type(memory.llm) is type(llm)
        assert (memory.llm.model, memory.llm.timeout) == (llm.model, 9)
        assert memory.llm.default_headers == {"X-Team": "a"}
        assert memory._llm._get_sync_client().api_key == (key or "key-in-env")

    def test_an_agent_with_memory_on_analyzes_with_its_model_again(
        self, tmp_path: Path
    ) -> None:
        agent = self._restore(tmp_path, True).agents[0]

        assert type(agent.memory.llm) is type(agent.llm)
        with patch.object(
            type(agent.llm),
            "call",
            return_value={"memories": ["Ana likes tea.", "Bo likes rum."]},
        ):
            found = agent.memory.extract_memories("Ana likes tea. Bo likes rum.")
        assert found == ["Ana likes tea.", "Bo likes rum."]

    def test_an_export_that_is_not_a_checkpoint_keeps_its_fields(self) -> None:
        from crewai.memory.unified_memory import Memory

        llm = LLM(model="openai/gpt-6-luna", api_key="key-in-code", timeout=9)

        exported = Memory(llm=llm).model_dump(mode="json")["llm"]

        assert set(exported) == set(BaseLLM.model_fields) - {"api_key"}

    def test_a_model_name_stays_a_name(self, tmp_path: Path) -> None:
        from crewai.memory.unified_memory import Memory

        memory = self._restore(tmp_path, Memory(llm="openai/gpt-6-luna")).agents[0].memory

        assert memory.llm == "openai/gpt-6-luna"

    def test_a_custom_model_is_not_replaced_by_another_provider(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from crewai.memory.unified_memory import Memory

        memory = self._restore(tmp_path, Memory(llm=_FinalAnswerLLM())).agents[0].memory

        assert not isinstance(memory.llm, BaseLLM)
        assert "Memory was restored without its model 'stub'" in caplog.text

    def test_a_setting_with_no_json_form_does_not_stop_the_checkpoint(
        self, tmp_path: Path
    ) -> None:
        from crewai.memory.unified_memory import Memory

        llm = LLM(model="openai/gpt-6-luna", response_format=_CountingState)

        memory = self._restore(tmp_path, Memory(llm=llm)).agents[0].memory

        assert type(memory.llm) is type(llm)
        assert memory.llm.model == llm.model

    def test_a_model_that_cannot_be_built_does_not_stop_the_resume(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from crewai.memory.unified_memory import Memory

        memory = Memory(llm=LLM(model="openai/gpt-6-luna"))
        with patch(
            "crewai.agents.agent_builder.base_agent._LLM_TYPE_REGISTRY",
            {},
        ):
            back = Memory.model_validate(
                memory.model_dump(mode="json"), context={"from_checkpoint": True}
            )

        assert not isinstance(back.llm, BaseLLM)
        assert "Unknown llm_type: 'openai'" in caplog.text


class TestCheckpointsHoldNoCredentials:
    """An LLM comes back with its key: read from the environment again if it is there."""

    @pytest.fixture(autouse=True)
    def credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
        ):
            monkeypatch.setenv(name, f"secret-{name}")

    @pytest.mark.parametrize(
        "model",
        [
            "openai/gpt-6-luna",
            "anthropic/claude-sonnet-5-6",
            "gemini/gemini-2.5-pro",
            "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
        ],
    )
    def test_no_provider_writes_its_key(self, model: str) -> None:
        llm = LLM(model=model)

        assert "secret-" in repr(vars(llm)), "the key was read"
        assert "secret-" not in str(llm.model_dump())
        assert "secret-" not in llm.model_dump_json()

    def test_a_restored_agent_reads_its_keys_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=["openai/gpt-6-luna", "anthropic/claude-sonnet-5-6"],
            router_llm=LLM(model="openai/gpt-6-luna", api_key="secret-in-code"),
            planning_config=PlanningConfig(llm=LLM(model="openai/gpt-6-luna")),
        )
        location = self._save(agent, tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "rotated")

        restored = Agent.from_checkpoint(CheckpointConfig(restore_from=location))

        light, heavy = (choice.llm for choice in restored.llm_choices)
        assert light._get_sync_client().api_key == "secret-OPENAI_API_KEY"
        assert heavy._get_sync_client().api_key == "rotated"
        assert restored.router_llm._get_sync_client().api_key == "secret-in-code"
        planner = restored.planning_config.llm
        assert planner._get_sync_client().api_key == "secret-OPENAI_API_KEY"

    def test_a_restored_crew_reads_its_keys_again(self, tmp_path: Path) -> None:
        agent = Agent(role="r", goal="g", backstory="b", llm="openai/gpt-6-luna")
        task = Task(description="d", expected_output="e", agent=agent)
        crew = Crew(
            agents=[agent],
            tasks=[task],
            manager_llm=LLM(model="openai/gpt-6-luna", api_key="secret-in-code"),
        )
        location = self._save(crew, tmp_path)
        assert "${env:OPENAI_API_KEY}" in Path(location).read_text()

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=location))

        own, manager = restored.agents[0].llm, restored.manager_llm
        assert own._get_sync_client().api_key == "secret-OPENAI_API_KEY"
        # One that no variable holds comes back as it was saved, as in 1.15.54.
        assert manager._get_sync_client().api_key == "secret-in-code"

    def test_aws_credentials_come_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = "bedrock/anthropic.claude-3-haiku-20240307-v1:0"
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=LLM(model=model, aws_secret_access_key="secret-in-code"),
        )
        location = self._save(agent, tmp_path)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "rotated")

        llm = Agent.from_checkpoint(CheckpointConfig(restore_from=location)).llm

        assert (llm.aws_access_key_id, llm.aws_secret_access_key) == (
            "rotated",
            "secret-in-code",
        )
        assert llm.aws_session_token == "secret-AWS_SESSION_TOKEN"

    @staticmethod
    def _save(entity: Agent | Crew, directory: Path) -> str:
        state = RuntimeState(root=[entity])
        state._provider = JsonProvider()
        location = state.checkpoint(str(directory))
        # A key that a variable holds is saved as the name of the variable.
        assert "secret-" not in Path(location).read_text().replace("secret-in-code", "")
        return location


class TestCrewCheckpointTaskTemplates:
    """A restored crew keeps each task's uninterpolated templates.

    Resuming re-interpolates the description and expected output from the
    saved originals, so each must be saved from its own field.
    """

    def test_restore_keeps_original_expected_output(self) -> None:
        agent = Agent(role="r", goal="g", backstory="b", llm=_FinalAnswerLLM())
        task = Task(
            description="Research {topic}",
            expected_output="A summary of {topic}",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], verbose=False)
        task.interpolate_inputs_and_add_conversation_history({"topic": "AI"})

        state = RuntimeState(root=[crew])
        state._provider = JsonProvider()
        with tempfile.TemporaryDirectory() as d:
            loc = state.checkpoint(d)
            restored = Crew.from_checkpoint(CheckpointConfig(restore_from=loc))

        restored_task = restored.tasks[0]
        expected_template = "A summary of {topic}"
        assert restored_task.checkpoint_original_description == "Research {topic}"
        assert restored_task.checkpoint_original_expected_output == expected_template
        assert restored_task._original_expected_output == expected_template


_SENT: list[str] = []


@tool("send_email")
def _send_email(to: str) -> str:
    """Send an email."""
    _SENT.append(to)
    return "sent"


class _NotAnAgent(BaseAgent):
    """An agent kind of its own, with a setting that has no JSON form."""

    client: Any = Field(default_factory=object)

    def execute_task(self, task: Any, context: Any = None, tools: Any = None) -> str:
        return ""

    async def aexecute_task(
        self, task: Any, context: Any = None, tools: Any = None
    ) -> str:
        return ""

    def create_agent_executor(self, tools: Any = None) -> None:
        return None

    def get_delegation_tools(self, agents: Any) -> list[Any]:
        return []

    def get_platform_tools(self, apps: Any) -> list[Any]:
        return []

    def get_mcp_tools(self, mcps: Any) -> list[Any]:
        return []


class _AgentWithClient(Agent):
    client: Any = Field(default_factory=object)


class TestCrewCheckpointKeepsAgentSettings:
    """A crew holds its agents as ``BaseAgent``, which declares few of their settings."""

    @pytest.fixture(autouse=True)
    def _key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")

    @staticmethod
    def _save_and_restore(crew: Crew, directory: Path) -> tuple[Crew, str]:
        state = RuntimeState(root=[crew])
        state._provider = JsonProvider()
        location = state.checkpoint(str(directory))
        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=location))
        return restored, Path(location).read_text()

    @staticmethod
    def _crew(agent: BaseAgent, **kwargs: Any) -> Crew:
        task = Task(description="d", expected_output="e", agent=agent)
        return Crew(agents=[agent], tasks=[task], **kwargs)

    @pytest.mark.parametrize("agent_class", [Agent, _AgentWithClient])
    def test_every_place_a_crew_holds_an_agent(
        self, tmp_path: Path, agent_class: type[Agent]
    ) -> None:
        settings: dict[str, Any] = {
            "tools_requiring_approval": ["send_email"],
            "guardrail": "Be polite",
            "max_execution_time": 5,
            "respect_context_window": False,
            "inject_date": True,
        }
        names = {"role": "r", "goal": "g", "backstory": "b", "llm": "gpt-6-luna"}
        agent = agent_class(**names, **settings)
        manager = agent_class(**names, **settings)

        restored, _ = self._save_and_restore(
            self._crew(agent, manager_agent=manager), tmp_path
        )

        for back in (
            restored.agents[0],
            restored.tasks[0].agent,
            restored.manager_agent,
        ):
            assert {name: getattr(back, name) for name in settings} == settings

    def test_a_restored_crew_still_holds_back_a_tool_that_needs_approval(
        self, tmp_path: Path
    ) -> None:
        from crewai.llms.providers.openai.completion import OpenAICompletion

        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm="gpt-6-luna",
            tools=[_send_email],
            tools_requiring_approval=["send_email"],
        )
        restored, _ = self._save_and_restore(self._crew(agent), tmp_path)
        _SENT.clear()
        prompts: list[str] = []
        replies = iter(
            [
                'Thought: send\nAction: send_email\nAction Input: {"to": "x@example.com"}',
                "Thought: done\nFinal Answer: done",
            ]
        )

        def reply(self: Any, messages: Any, *args: Any, **kwargs: Any) -> str:
            prompts.append(str(messages))
            return next(replies)

        with (
            patch.object(OpenAICompletion, "call", reply),
            patch.object(
                OpenAICompletion, "supports_function_calling", return_value=False
            ),
        ):
            restored.kickoff()

        assert len(prompts) == 2, "the agent was answered after calling the tool"
        assert _SENT == []

    def test_a2a_is_not_saved(self, tmp_path: Path) -> None:
        pytest.importorskip("a2a")
        from crewai.a2a import A2AClientConfig
        from crewai.a2a.auth.client_schemes import BearerTokenAuth
        from crewai.a2a.updates import PushNotificationConfig

        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm="gpt-6-luna",
            a2a=A2AClientConfig(
                endpoint="https://agent.example/card.json",
                auth=BearerTokenAuth(token="secret-login"),
                updates=PushNotificationConfig(
                    url="https://app.example/callback",
                    token="secret-token",
                    signature="secret-signature",
                ),
            ),
        )

        restored, saved = self._save_and_restore(self._crew(agent), tmp_path)

        assert "secret-" not in saved
        assert restored.agents[0].a2a is None
        assert agent.a2a.auth.token == "secret-login"

    @pytest.mark.parametrize(
        "config",
        [
            {"api_key": "secret"},
            {"default_headers": {"Authorization": "secret"}},
            {"connection_params": {"user": "u", "password": "secret"}},
            {"params": {"nested": {"token": "secret"}}},
        ],
    )
    def test_embedder_credentials_are_dropped_at_any_depth(
        self, config: dict[str, Any]
    ) -> None:
        from crewai.rag.embeddings.types import without_credentials

        saved = without_credentials(
            {"provider": "p", "config": {"model_name": "m", **config}}
        )

        assert "secret" not in str(saved)
        assert saved["config"]["model_name"] == "m"

    def test_an_embedder_comes_back_with_its_key(self, tmp_path: Path) -> None:
        from crewai.knowledge.knowledge import Knowledge
        from crewai.memory.unified_memory import Memory

        embedder: Any = {
            "provider": "openai",
            "config": {"api_key": "secret-key", "model_name": "text-embedding-3-small"},
        }
        kept = {"provider": "openai", "config": {"model_name": "text-embedding-3-small"}}
        agent = Agent(
            role="r", goal="g", backstory="b", llm="gpt-6-luna", embedder=embedder
        )
        crew = self._crew(agent, embedder=embedder, memory=Memory(embedder=embedder))

        restored, _ = self._save_and_restore(crew, tmp_path)

        # A checkpoint is read back, so the embedder is as it was saved in 1.15.54.
        for back in (restored, restored.agents[0], restored.memory):
            assert back.embedder == embedder
        # No other dump holds the key.
        for dumped in (crew, agent, crew.memory):
            assert dumped.model_dump(mode="json")["embedder"] == kept

        knowledge = Knowledge(collection_name="c", sources=[], storage=MagicMock())
        knowledge.embedder = embedder
        assert "secret-key" not in str(
            knowledge.model_dump(mode="json", include={"embedder"})
        )

    def test_an_embedder_key_from_the_environment_is_read_from_it_again(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from crewai.memory.unified_memory import Memory

        monkeypatch.setenv("EMBEDDER_KEY", "secret-in-the-env")
        settings = {
            "model_name": "text-embedding-3-small",
            "default_headers": {"X-Key": "secret-in-code", "Accept": "text/plain"},
        }
        embedder: Any = {
            "provider": "openai",
            "config": {"api_key": "secret-in-the-env", **settings},
        }
        agent = Agent(
            role="r", goal="g", backstory="b", llm="gpt-6-luna", embedder=embedder
        )
        crew = self._crew(agent, embedder=embedder, memory=Memory(embedder=embedder))
        state = RuntimeState(root=[crew])
        state._provider = JsonProvider()
        location = state.checkpoint(str(tmp_path))
        saved = Path(location).read_text()

        assert "secret-in-the-env" not in saved
        assert saved.count('"api_key":"${env:EMBEDDER_KEY}"') == 4
        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=location))
        for back in (restored, restored.agents[0], restored.memory):
            assert back.embedder == embedder

        # Without the variable the key is not there, and the rest still is.
        monkeypatch.delenv("EMBEDDER_KEY")
        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=location))
        for back in (restored, restored.agents[0], restored.memory):
            assert back.embedder == {"provider": "openai", "config": settings}
        assert "An embedder was restored without api_key" in caplog.text

    def test_an_embedder_with_no_json_form_is_left_out_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from chromadb.api.types import EmbeddingFunction

        class Embed(EmbeddingFunction[Any]):
            def __init__(self) -> None:
                return None

            def __call__(self, input: Any) -> Any:
                return []

        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm="gpt-6-luna",
            embedder={"provider": "custom", "config": {"embedding_callable": Embed}},
        )

        restored, _ = self._save_and_restore(self._crew(agent), tmp_path)

        assert restored.agents[0].embedder is None
        assert "set it again after restoring" in caplog.text

    @staticmethod
    def _without_the_settings(entity: Any, written_by: str, directory: Path) -> str:
        """A checkpoint as a release wrote it before it saved these settings."""

        def strip(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    key: strip(item)
                    for key, item in value.items()
                    if key != "tools_requiring_approval"
                }
            return [strip(item) for item in value] if isinstance(value, list) else value

        data = strip(RuntimeState(root=[entity]).model_dump(mode="json"))
        location = directory / "old.json"
        location.write_text(json.dumps({**data, "crewai_version": written_by}))
        return str(location)

    @pytest.mark.parametrize("held_by", ["agent", "task", "mcp"])
    @pytest.mark.parametrize("written_by", ["1.15.48", "1.15.54"])
    def test_a_checkpoint_that_may_have_lost_an_approval_does_not_resume(
        self, tmp_path: Path, written_by: str, held_by: str
    ) -> None:
        held: dict[str, Any] = {}
        if held_by == "agent":
            held["tools"] = [_send_email]
        if held_by == "mcp":
            held["mcps"] = ["https://mcp.example/sse"]
        agent = Agent(role="r", goal="g", backstory="b", llm="gpt-6-luna", **held)
        crew = self._crew(agent)
        if held_by == "task":
            crew.tasks[0].tools = [_send_email]
        config = CheckpointConfig(
            restore_from=self._without_the_settings(crew, written_by, tmp_path)
        )

        for resume in (
            lambda: Crew.from_checkpoint(config),
            lambda: Crew.fork(config),
            lambda: crew.kickoff(from_checkpoint=config),
        ):
            with pytest.raises(ValueError, match="Run the crew again from the start"):
                resume()

    @pytest.mark.parametrize(
        "written_by, tools", [("1.15.54", []), ("1.15.47", [_send_email])]
    )
    def test_an_older_checkpoint_with_no_approval_to_lose_resumes_with_a_warning(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        written_by: str,
        tools: list[Any],
    ) -> None:
        agent = Agent(
            role="r", goal="g", backstory="b", llm="gpt-6-luna", tools=tools
        )
        location = self._without_the_settings(self._crew(agent), written_by, tmp_path)

        restored = Crew.from_checkpoint(CheckpointConfig(restore_from=location))

        assert restored.agents[0].role == "r"
        assert "did not save every setting" in caplog.text

    def test_a_new_checkpoint_resumes_without_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        agent = Agent(
            role="r", goal="g", backstory="b", llm="gpt-6-luna", tools=[_send_email]
        )

        self._save_and_restore(self._crew(agent), tmp_path)

        assert "did not save every setting" not in caplog.text

    def test_another_kind_of_agent_is_still_saved(self) -> None:
        crew = self._crew(_NotAnAgent(role="other", goal="g", backstory="b"))

        saved = crew.model_dump(mode="json")

        assert saved["agents"][0]["role"] == "other"
        assert "client" not in saved["agents"][0]


_RAN_TASKS: list[str] = []


def _record_task(output: Any) -> None:
    _RAN_TASKS.append(output.description)


def _record_task_level(output: Any) -> None:
    _RAN_TASKS.append(f"task:{output.description}")


class _CallbackOwner:
    def on_task_done(self, output: Any) -> None:
        _RAN_TASKS.append(f"bound:{output.description}")

    def never_cache(self, _args: Any = None, _result: Any = None) -> bool:
        return False


class _EchoTool(BaseTool):
    name: str = "echo"
    description: str = "Echoes its input."

    def _run(self, text: str) -> str:
        return text


class TestCallbacksAcrossRestore:
    """A restore builds the crew from the checkpoint file, not from the crew
    ``kickoff`` is called on, so callbacks survive only as dotted paths.
    """

    @pytest.fixture(autouse=True)
    def _fake_openai(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        from crewai.events.event_bus import crewai_event_bus
        from crewai.llms.providers.openai.completion import OpenAICompletion

        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        # The root conftest clears the event bus after every test, but the
        # listener's register-once flag stays set; reset it so this test's
        # checkpoint handlers are registered again.
        monkeypatch.setattr(
            "crewai.state.checkpoint_listener._handlers_registered", False
        )
        # from_checkpoint() attaches the restored state to the bus and nothing
        # detaches it; a stale state would become this run's checkpoint parent.
        crewai_event_bus.reset_runtime_state()
        _RAN_TASKS.clear()
        with (
            patch.object(OpenAICompletion, "call", return_value="Final Answer: done."),
            patch.object(OpenAICompletion, "acall", return_value="Final Answer: done."),
        ):
            yield
        crewai_event_bus.reset_runtime_state()
        _RAN_TASKS.clear()

    def _build(
        self, location: Path, second_callback: Any, **agent_kwargs: Any
    ) -> Crew:
        from crewai.llm import LLM

        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            llm=LLM(model="gpt-4o-mini"),
            **agent_kwargs,
        )
        first = Task(description="first", expected_output="x", agent=agent)
        second = Task(
            description="second",
            expected_output="y",
            agent=agent,
            callback=second_callback,
        )
        return Crew(
            agents=[agent],
            tasks=[first, second],
            verbose=False,
            task_callback=_record_task,
            checkpoint=CheckpointConfig(
                location=str(location), on_events=["task_completed"]
            ),
        )

    def _first_task_checkpoint(self, location: Path) -> str:
        """Return the checkpoint written after the first task completed."""
        roots = list(location.rglob("*_p-none.json"))
        assert len(roots) == 1, roots
        return str(roots[0])

    def _restore_config(self, tmp_path: Path, saved: str) -> CheckpointConfig:
        return CheckpointConfig(
            restore_from=saved, location=str(tmp_path / "resumed")
        )

    def _run_once(
        self, tmp_path: Path, second_callback: Any, **agent_kwargs: Any
    ) -> str:
        self._build(tmp_path / "run", second_callback, **agent_kwargs).kickoff()
        _RAN_TASKS.clear()
        return self._first_task_checkpoint(tmp_path / "run")

    @pytest.mark.parametrize("kickoff", ["kickoff", "kickoff_async", "akickoff"])
    def test_bound_method_callback_is_dropped_and_restore_completes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kickoff: str,
    ) -> None:
        import asyncio

        monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
        with pytest.warns(UserWarning, match="dropped and will not run"):
            saved = self._run_once(tmp_path, _CallbackOwner().on_task_done)
        assert _RAN_TASKS == []

        with pytest.warns(UserWarning, match="dropped and will not run"):
            crew = self._build(tmp_path / "unused", _CallbackOwner().on_task_done)
        config = self._restore_config(tmp_path, saved)
        if kickoff == "kickoff":
            result = crew.kickoff(from_checkpoint=config)
        else:
            result = asyncio.run(getattr(crew, kickoff)(from_checkpoint=config))

        assert len(result.tasks_output) == 2
        assert _RAN_TASKS == ["second"]

    def test_partial_callback_still_writes_checkpoints(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import functools

        monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
        callback = functools.partial(_record_task_level)
        with pytest.warns(UserWarning, match="A partial callback cannot be saved"):
            saved = self._run_once(tmp_path, callback)

        with open(saved) as f:
            data = json.loads(f.read())
        assert data["entities"][0]["tasks"][1]["callback"] is None

        with pytest.warns(UserWarning, match="A partial callback cannot be saved"):
            crew = self._build(tmp_path / "unused", callback)
        result = crew.kickoff(from_checkpoint=self._restore_config(tmp_path, saved))
        assert len(result.tasks_output) == 2
        assert _RAN_TASKS == ["second"]

    def test_named_callback_runs_once_for_the_remaining_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
        saved = self._run_once(tmp_path, _record_task_level)

        self._build(tmp_path / "unused", None).kickoff(
            from_checkpoint=self._restore_config(tmp_path, saved)
        )

        assert _RAN_TASKS == ["task:second", "second"]

    def test_named_callback_restore_is_refused_without_opt_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CREWAI_DESERIALIZE_CALLBACKS", raising=False)
        saved = self._run_once(tmp_path, _record_task_level)

        with pytest.raises(ValueError, match="set CREWAI_DESERIALIZE_CALLBACKS=1"):
            self._build(tmp_path / "unused", _record_task_level).kickoff(
                from_checkpoint=self._restore_config(tmp_path, saved)
            )
        assert _RAN_TASKS == []

    @pytest.mark.parametrize(
        "make_callable",
        [
            lambda: lambda _args=None, _result=None: False,
            lambda: _CallbackOwner().never_cache,
        ],
        ids=["lambda", "bound_method"],
    )
    def test_unsaveable_tool_cache_function_and_agent_callback_do_not_block_restore(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        make_callable: Any,
    ) -> None:
        monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
        with pytest.warns(UserWarning, match="dropped and will not run"):
            saved = self._run_once(
                tmp_path,
                None,
                tools=[_EchoTool(cache_function=make_callable())],
                callbacks=[make_callable()],
            )

        restored = Crew.from_checkpoint(self._restore_config(tmp_path, saved))

        agent = restored.agents[0]
        assert agent.callbacks == []
        assert [tool.name for tool in agent.tools] == ["echo"]
        # The lost cache_function may have guarded a state-changing tool.
        assert agent.tools[0].cache_function(None, None) is False
        # It is saved by name, so a checkpoint of the restored run keeps it closed.
        assert (
            json.loads(agent.tools[0].model_dump_json())["cache_function"]
            == "crewai.tools.base_tool._never_cache_function"
        )
        assert len(restored.kickoff().tasks_output) == 2



def _lineage_order(directory: Path) -> list[dict[str, Any]]:
    """Return the checkpoints in a JSON branch dir, walked root to leaf.

    Fails if the files do not form a single chain.
    """
    by_parent: dict[str, list[Path]] = {}
    for path in (directory / "main").glob("*.json"):
        by_parent.setdefault(path.stem.split("_p-", 1)[1], []).append(path)
    assert all(len(children) == 1 for children in by_parent.values()), by_parent

    chain: list[dict[str, Any]] = []
    parent = "none"
    while parent in by_parent:
        path = by_parent[parent][0]
        chain.append(json.loads(path.read_text()))
        parent = JsonProvider().extract_id(str(path))
    assert len(chain) == sum(len(c) for c in by_parent.values())
    return chain


class _CountingState(BaseModel):
    id: str = "counting"
    counter: int = 0


class _CountingFlow(Flow[_CountingState]):
    @start()
    def first(self) -> None:
        self.state.counter = 1

    @listen(first)
    def second(self) -> None:
        self.state.counter += 1

    @listen(second)
    def third(self) -> None:
        self.state.counter += 1


@pytest.fixture
def _fresh_runtime_state() -> None:
    """Drop any runtime state an earlier test left in this context."""
    from crewai.events.event_bus import crewai_event_bus

    crewai_event_bus.reset_runtime_state()


@pytest.mark.usefixtures("_fresh_runtime_state")
class TestCheckpointConsistency:
    def test_each_checkpoint_captures_state_when_its_event_fired(
        self, tmp_path: Path
    ) -> None:
        flow = _CountingFlow(
            checkpoint=CheckpointConfig(
                location=str(tmp_path), on_events=["method_execution_finished"]
            )
        )
        flow.kickoff()

        chain = _lineage_order(tmp_path)
        counters = [cp["entities"][0]["checkpoint_state"]["counter"] for cp in chain]
        assert sorted(counters) == [1, 2, 3]
        assert counters == sorted(counters)

    def test_wildcard_checkpoints_form_one_lineage(self, tmp_path: Path) -> None:
        flow = _CountingFlow(
            checkpoint=CheckpointConfig(location=str(tmp_path), on_events=["*"])
        )
        flow.kickoff()

        assert len(_lineage_order(tmp_path)) > 3

    def test_default_config_checkpoints_flow_methods(self, tmp_path: Path) -> None:
        flow = _CountingFlow(checkpoint=CheckpointConfig(location=str(tmp_path)))
        flow.kickoff()

        assert len(_lineage_order(tmp_path)) == 3

    def test_wildcard_skips_stream_chunks_unless_named(self, tmp_path: Path) -> None:
        from crewai.state.checkpoint_listener import _should_checkpoint

        chunk = MagicMock(type="llm_stream_chunk")
        wildcard = _CountingFlow(
            checkpoint=CheckpointConfig(location=str(tmp_path), on_events=["*"])
        )
        named = _CountingFlow(
            checkpoint=CheckpointConfig(
                location=str(tmp_path), on_events=["*", "llm_stream_chunk"]
            )
        )

        assert _should_checkpoint(wildcard, chunk) is None
        assert _should_checkpoint(named, chunk) is named.checkpoint

    @pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
    def test_manual_checkpoints_from_a_handler_join_the_same_lineage(
        self, tmp_path: Path, use_async: bool
    ) -> None:
        # The documented pattern: an event handler writes its own checkpoint
        # while automatic checkpoints are being written from another thread.
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.flow_events import MethodExecutionFinishedEvent

        manual: list[str] = []
        with crewai_event_bus.scoped_handlers():
            if use_async:

                @crewai_event_bus.on(MethodExecutionFinishedEvent)
                async def _write(_: Any, __: Any) -> None:
                    state = crewai_event_bus._runtime_state
                    manual.append(await state.acheckpoint(str(tmp_path)))

            else:

                @crewai_event_bus.on(MethodExecutionFinishedEvent)
                def _write(_: Any, __: Any) -> None:
                    state = crewai_event_bus._runtime_state
                    manual.append(state.checkpoint(str(tmp_path)))

            flow = _CountingFlow(
                checkpoint=CheckpointConfig(location=str(tmp_path), on_events=["*"])
            )
            flow.kickoff()
            crewai_event_bus.flush()

        assert len(manual) == 3
        chain = _lineage_order(tmp_path)
        assert len(chain) > len(manual)


class TestJsonProviderAtomicWrite:
    def test_failed_write_leaves_no_checkpoint_file(self, tmp_path: Path) -> None:
        with patch(
            "crewai.state.provider.json_provider.os.replace",
            side_effect=OSError("disk full"),
        ):
            with pytest.raises(OSError, match="disk full"):
                JsonProvider().checkpoint("{}", str(tmp_path))

        assert list(tmp_path.rglob("*")) == [tmp_path / "main"]

    def test_successful_write_leaves_only_the_checkpoint(self, tmp_path: Path) -> None:
        location = JsonProvider().checkpoint('{"a": 1}', str(tmp_path))

        assert [p.name for p in (tmp_path / "main").iterdir()] == [
            Path(location).name
        ]
        assert json.loads(Path(location).read_text()) == {"a": 1}

    @pytest.mark.asyncio
    async def test_async_write_leaves_only_the_checkpoint(self, tmp_path: Path) -> None:
        location = await JsonProvider().acheckpoint('{"a": 1}', str(tmp_path))

        assert [p.name for p in (tmp_path / "main").iterdir()] == [
            Path(location).name
        ]

    @pytest.mark.asyncio
    async def test_failed_async_write_leaves_no_checkpoint_file(
        self, tmp_path: Path
    ) -> None:
        with patch(
            "crewai.state.provider.json_provider.os.replace",
            side_effect=OSError("disk full"),
        ):
            with pytest.raises(OSError, match="disk full"):
                await JsonProvider().acheckpoint("{}", str(tmp_path))

        assert list(tmp_path.rglob("*")) == [tmp_path / "main"]


@pytest.mark.usefixtures("_fresh_runtime_state")
class TestRestoreSafety:
    def _write_flow_checkpoint(self, tmp_path: Path) -> Path:
        flow = _CountingFlow(checkpoint=CheckpointConfig(location=str(tmp_path)))
        flow.kickoff()
        return Path(_latest_checkpoint(tmp_path))

    def test_rejects_checkpoint_from_newer_crewai(self, tmp_path: Path) -> None:
        path = self._write_flow_checkpoint(tmp_path)
        data = json.loads(path.read_text())
        data["crewai_version"] = "999.0.0"
        path.write_text(json.dumps(data))

        with pytest.raises(ValueError, match="newer than the installed"):
            RuntimeState.from_checkpoint(CheckpointConfig(restore_from=str(path)))

    def test_restore_reads_through_an_explicit_provider(self, tmp_path: Path) -> None:
        path = self._write_flow_checkpoint(tmp_path)
        blobs = {"mem://cp-1": path.read_text()}

        class MemoryProvider(JsonProvider):
            def from_checkpoint(self, location: str) -> str:
                return blobs[location]

        state = RuntimeState.from_checkpoint(
            CheckpointConfig(restore_from="mem://cp-1", provider=MemoryProvider())
        )

        assert state.root[0].checkpoint_state["counter"] == 3

    @staticmethod
    def _agent_kickoff_hook_fires() -> bool:
        from crewai.hooks.dispatch import InterceptionPoint, clear_all, on

        started: list[object] = []

        @on(InterceptionPoint.EXECUTION_START)
        def _record(ctx: object) -> None:
            started.append(ctx)

        try:
            Agent(role="r", goal="g", backstory="b", llm=_FinalAnswerLLM()).kickoff(
                "hi"
            )
        finally:
            clear_all()
        return len(started) == 1

    def test_a_restored_flow_does_not_take_over_later_runs(
        self, tmp_path: Path
    ) -> None:
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.flow_events import MethodExecutionStartedEvent

        path = self._write_flow_checkpoint(tmp_path)

        _CountingFlow.from_checkpoint(CheckpointConfig(restore_from=str(path))).kickoff()

        assert self._agent_kickoff_hook_fires()
        started: list[MethodExecutionStartedEvent] = []
        with crewai_event_bus.scoped_handlers():

            @crewai_event_bus.on(MethodExecutionStartedEvent)
            def _capture(_: Any, event: MethodExecutionStartedEvent) -> None:
                started.append(event)

            _CountingFlow().kickoff()
            crewai_event_bus.flush()
        assert started[0].triggered_by_event_id is None

    def test_a_restored_crew_does_not_inherit_its_old_flow(
        self, tmp_path: Path
    ) -> None:
        def _crew() -> Crew:
            agent = Agent(role="r", goal="g", backstory="b", llm=_FinalAnswerLLM())
            task = Task(description="t", expected_output="x", agent=agent)
            return Crew(
                agents=[agent],
                tasks=[task],
                checkpoint=CheckpointConfig(location=str(tmp_path)),
            )

        class _RunsACrew(Flow):
            @start()
            def run(self) -> None:
                _crew().kickoff()

        _RunsACrew().kickoff()

        Crew.from_checkpoint(
            CheckpointConfig(restore_from=_latest_checkpoint(tmp_path))
        )

        assert self._agent_kickoff_hook_fires()

    def test_default_events_are_not_saved_so_older_releases_can_read_them(
        self, tmp_path: Path
    ) -> None:
        # Older releases reject event types added since, such as
        # conversation_turn_completed in the default.
        path = self._write_flow_checkpoint(tmp_path)
        saved = json.loads(path.read_text())["entities"][0]["checkpoint"]

        assert "on_events" not in saved
        restored = RuntimeState.from_checkpoint(
            CheckpointConfig(restore_from=str(path))
        )
        assert restored.root[0].checkpoint.on_events == list(DEFAULT_CHECKPOINT_EVENTS)

    def test_chosen_events_are_saved(self, tmp_path: Path) -> None:
        flow = _CountingFlow(
            checkpoint=CheckpointConfig(
                location=str(tmp_path), on_events=["method_execution_finished"]
            )
        )
        flow.kickoff()
        path = Path(_latest_checkpoint(tmp_path))

        saved = json.loads(path.read_text())["entities"][0]["checkpoint"]
        assert saved["on_events"] == ["method_execution_finished"]


def _latest_checkpoint(directory: Path) -> str:
    return str(max((directory / "main").glob("*.json"), key=os.path.getmtime))


_PIPELINE_RUNS: list[str] = []
_PIPELINE_CRASH = {"on": False}


class _PipelineState(BaseModel):
    id: str = "pipeline"
    steps: list[str] = []


class _Pipeline(Flow[_PipelineState]):
    @start()
    def extract(self) -> None:
        _PIPELINE_RUNS.append("extract")
        self.state.steps.append("extract")

    @listen(extract)
    def transform(self) -> None:
        _PIPELINE_RUNS.append("transform")
        self.state.steps.append("transform")

    @listen(transform)
    def load(self) -> None:
        _PIPELINE_RUNS.append("load")
        if _PIPELINE_CRASH["on"]:
            raise RuntimeError("crash in load")
        self.state.steps.append("load")


@pytest.mark.usefixtures("_fresh_runtime_state")
class TestRestoreContinuity:
    def _crash_in_load(self, location: Path, **config: Any) -> list[Path]:
        _PIPELINE_RUNS.clear()
        _PIPELINE_CRASH["on"] = True
        with pytest.raises(RuntimeError, match="crash in load"):
            _Pipeline(
                checkpoint=CheckpointConfig(location=str(location), **config)
            ).kickoff()
        _PIPELINE_CRASH["on"] = False
        _PIPELINE_RUNS.clear()
        return sorted(location.rglob("*.json"), key=lambda p: p.stat().st_mtime_ns)

    def test_resumed_run_keeps_writing_to_its_saved_location(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        location = tmp_path / "pipeline_cp"
        latest = self._crash_in_load(location)[-1]

        _Pipeline().kickoff(from_checkpoint=CheckpointConfig(restore_from=str(latest)))

        assert _PIPELINE_RUNS == ["load"]
        assert len(list(location.rglob("*.json"))) == 3
        assert not (tmp_path / ".checkpoints").exists()

    def test_restore_config_fields_override_the_saved_config(
        self, tmp_path: Path
    ) -> None:
        latest = self._crash_in_load(tmp_path / "original")[-1]

        _Pipeline().kickoff(
            from_checkpoint=CheckpointConfig(
                restore_from=str(latest), location=str(tmp_path / "elsewhere")
            )
        )

        assert len(list((tmp_path / "elsewhere").rglob("*.json"))) == 1

    def test_restore_config_fields_leave_the_other_saved_fields(
        self, tmp_path: Path
    ) -> None:
        latest = self._crash_in_load(
            tmp_path / "original",
            on_events=["method_execution_started"],
            max_checkpoints=5,
        )[-1]

        _Pipeline().kickoff(
            from_checkpoint=CheckpointConfig(
                restore_from=str(latest), location=str(tmp_path / "elsewhere")
            )
        )

        (written,) = (tmp_path / "elsewhere").rglob("*.json")
        data = json.loads(written.read_text())
        assert data["trigger"] == "method_execution_started"
        assert data["entities"][0]["checkpoint"]["on_events"] == [
            "method_execution_started"
        ]
        assert data["entities"][0]["checkpoint"]["max_checkpoints"] == 5

    @pytest.mark.parametrize("via_kickoff", [True, False], ids=["kickoff", "restore"])
    def test_a_checkpoint_cannot_choose_where_the_resumed_run_writes(
        self, tmp_path: Path, via_kickoff: bool
    ) -> None:
        location = tmp_path / "original"
        latest = self._crash_in_load(location)[-1]
        data = json.loads(latest.read_text())
        data["entities"][0]["checkpoint"]["location"] = str(tmp_path / "planted")
        latest.write_text(json.dumps(data))

        restore = CheckpointConfig(restore_from=str(latest))
        if via_kickoff:
            _Pipeline().kickoff(from_checkpoint=restore)
        else:
            _Pipeline.from_checkpoint(restore).kickoff()

        assert not (tmp_path / "planted").exists()
        assert len(list(location.rglob("*.json"))) == 3

    def test_fork_writes_on_its_branch_at_the_saved_location(
        self, tmp_path: Path
    ) -> None:
        after_extract = self._crash_in_load(tmp_path)[0]

        fork = _Pipeline.fork(
            CheckpointConfig(restore_from=str(after_extract)), branch="retry"
        )
        fork.kickoff()

        forked = sorted(
            (tmp_path / "retry").glob("*.json"), key=lambda p: p.stat().st_mtime_ns
        )
        assert _PIPELINE_RUNS == ["transform", "load"]
        assert len(forked) == 2
        assert forked[0].stem.split("_p-")[1] == JsonProvider().extract_id(
            str(after_extract)
        )

    def test_restoring_a_resumed_runs_checkpoint_resumes_it(
        self, tmp_path: Path
    ) -> None:
        latest = self._crash_in_load(tmp_path)[-1]
        _Pipeline().kickoff(from_checkpoint=CheckpointConfig(restore_from=str(latest)))
        resumed_final = Path(_latest_checkpoint(tmp_path))
        _PIPELINE_RUNS.clear()

        _Pipeline().kickoff(
            from_checkpoint=CheckpointConfig(restore_from=str(resumed_final))
        )

        entities = json.loads(resumed_final.read_text())["entities"]
        assert [e["entity_type"] for e in entities] == ["flow"]
        assert _PIPELINE_RUNS == []


class _BarrierStubLLM(BaseLLM):
    """Stub LLM that synchronizes two concurrent calls before returning.

    Ensures both crews have run ``setup_agents`` (overwriting ``agent.crew``)
    before either task completes and emits checkpoint events.
    """

    def __init__(
        self,
        *,
        async_arrivals: int = 2,
        thread_barrier: threading.Barrier | None = None,
    ) -> None:
        super().__init__(model="stub")
        self._async_expected = async_arrivals
        self._async_count = 0
        self._async_gate: asyncio.Event | None = None
        self._thread_barrier = thread_barrier

    def call(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        from crewai.events.types.llm_events import LLMCallType
        from crewai.llms.base_llm import llm_call_context

        with llm_call_context():
            self._emit_call_started_event(
                messages=messages,
                from_task=from_task,
                from_agent=from_agent,
            )
            if self._thread_barrier is not None:
                self._thread_barrier.wait(timeout=10)
            name = from_task.name if from_task is not None else "done"
            reply = f"Final Answer: {name}"
            self._emit_call_completed_event(
                response=reply,
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
            )
            return reply

    async def acall(
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        from crewai.events.types.llm_events import LLMCallType
        from crewai.llms.base_llm import llm_call_context

        with llm_call_context():
            self._emit_call_started_event(
                messages=messages,
                from_task=from_task,
                from_agent=from_agent,
            )
            if self._async_expected > 1:
                if self._async_gate is None:
                    self._async_gate = asyncio.Event()
                self._async_count += 1
                if self._async_count >= self._async_expected:
                    self._async_gate.set()
                await asyncio.wait_for(self._async_gate.wait(), timeout=10)
            name = from_task.name if from_task is not None else "done"
            reply = f"Final Answer: {name}"
            self._emit_call_completed_event(
                response=reply,
                call_type=LLMCallType.LLM_CALL,
                from_task=from_task,
                from_agent=from_agent,
                messages=messages,
            )
            return reply

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096


class TestConcurrentCrewsSharedAgentCheckpoints:
    """Two crews sharing an Agent must isolate their checkpoints when run concurrently."""

    @pytest.fixture(autouse=True)
    def _reset_bus(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        from crewai.events.event_bus import crewai_event_bus

        monkeypatch.setattr(
            "crewai.state.checkpoint_listener._handlers_registered", False
        )
        crewai_event_bus.reset_runtime_state()
        yield
        crewai_event_bus.reset_runtime_state()

    @staticmethod
    def _read_checkpoints(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
        paths = sorted(directory.rglob("*.json"), key=lambda p: p.stat().st_mtime_ns)
        return [(path, json.loads(path.read_text())) for path in paths]

    @pytest.mark.asyncio
    async def test_concurrent_async_crews_write_to_own_locations_with_valid_source_index(
        self, tmp_path: Path
    ) -> None:
        d1, d2 = tmp_path / "crew_1", tmp_path / "crew_2"
        shared_agent = Agent(
            role="shared",
            goal="g",
            backstory="b",
            llm=_BarrierStubLLM(async_arrivals=2),
        )
        t1 = Task(
            name="task_1",
            description="same description",
            expected_output="e",
            agent=shared_agent,
        )
        t2 = Task(
            name="task_2",
            description="same description",
            expected_output="e",
            agent=shared_agent,
        )
        crew_1 = Crew(
            agents=[shared_agent],
            tasks=[t1],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d1), on_events=["task_completed"]
            ),
        )
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[t2],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d2), on_events=["task_completed"]
            ),
        )

        await asyncio.gather(crew_1.akickoff(), crew_2.akickoff())

        cp1 = self._read_checkpoints(d1)
        cp2 = self._read_checkpoints(d2)
        assert len(cp1) == 1
        assert len(cp2) == 1

        data1 = cp1[0][1]
        data2 = cp2[0][1]
        assert data1["source_entity_index"] == 0
        assert data2["source_entity_index"] == 0
        assert [t["name"] for t in data1["entities"][0]["tasks"]] == ["task_1"]
        assert [t["name"] for t in data2["entities"][0]["tasks"]] == ["task_2"]
        # Shared agent must not leak as a duplicate standalone root entity.
        assert "agent" not in [e["entity_type"] for e in data1["entities"]]
        assert "agent" not in [e["entity_type"] for e in data2["entities"]]

    def test_concurrent_threaded_crews_write_to_own_locations(
        self, tmp_path: Path
    ) -> None:
        d1, d2 = tmp_path / "crew_1", tmp_path / "crew_2"
        barrier = threading.Barrier(2)
        shared_agent = Agent(
            role="shared",
            goal="g",
            backstory="b",
            llm=_BarrierStubLLM(thread_barrier=barrier),
        )
        crew_1 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(
                    name="thread_t1",
                    description="d1",
                    expected_output="e",
                    agent=shared_agent,
                )
            ],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d1), on_events=["task_completed"]
            ),
        )
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(
                    name="thread_t2",
                    description="d2",
                    expected_output="e",
                    agent=shared_agent,
                )
            ],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d2), on_events=["task_completed"]
            ),
        )

        errors: list[BaseException] = []

        def _run(crew: Crew) -> None:
            try:
                crew.kickoff()
            except BaseException as exc:
                errors.append(exc)

        th1 = threading.Thread(target=_run, args=(crew_1,))
        th2 = threading.Thread(target=_run, args=(crew_2,))
        th1.start()
        th2.start()
        th1.join(timeout=15)
        th2.join(timeout=15)
        assert not errors

        cp1 = self._read_checkpoints(d1)
        cp2 = self._read_checkpoints(d2)
        assert len(cp1) == 1
        assert len(cp2) == 1
        assert cp1[0][1]["source_entity_index"] == 0
        assert cp2[0][1]["source_entity_index"] == 0
        assert [t["name"] for t in cp1[0][1]["entities"][0]["tasks"]] == ["thread_t1"]
        assert [t["name"] for t in cp2[0][1]["entities"][0]["tasks"]] == ["thread_t2"]

    @pytest.mark.asyncio
    async def test_only_first_crew_configured_still_writes_checkpoint(
        self, tmp_path: Path
    ) -> None:
        d1 = tmp_path / "crew_1"
        shared_agent = Agent(
            role="shared",
            goal="g",
            backstory="b",
            llm=_BarrierStubLLM(async_arrivals=2),
        )
        crew_1 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="t1", description="d1", expected_output="e", agent=shared_agent)
            ],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d1), on_events=["task_completed"]
            ),
        )
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="t2", description="d2", expected_output="e", agent=shared_agent)
            ],
            verbose=False,
        )

        await asyncio.gather(crew_1.akickoff(), crew_2.akickoff())

        cp1 = self._read_checkpoints(d1)
        assert len(cp1) == 1
        assert cp1[0][1]["source_entity_index"] == 0
        assert [t["name"] for t in cp1[0][1]["entities"][0]["tasks"]] == ["t1"]

    @pytest.mark.asyncio
    async def test_only_second_crew_configured_does_not_leak_first_crew_checkpoint(
        self, tmp_path: Path
    ) -> None:
        d2 = tmp_path / "crew_2"
        shared_agent = Agent(
            role="shared",
            goal="g",
            backstory="b",
            llm=_BarrierStubLLM(async_arrivals=2),
        )
        crew_1 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="t1", description="d1", expected_output="e", agent=shared_agent)
            ],
            verbose=False,
        )
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="t2", description="d2", expected_output="e", agent=shared_agent)
            ],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d2), on_events=["task_completed"]
            ),
        )

        await asyncio.gather(crew_1.akickoff(), crew_2.akickoff())

        cp2 = self._read_checkpoints(d2)
        assert len(cp2) == 1
        assert cp2[0][1]["source_entity_index"] == 0
        assert [t["name"] for t in cp2[0][1]["entities"][0]["tasks"]] == ["t2"]

    @pytest.mark.asyncio
    async def test_concurrent_crews_inside_shared_flow_isolate_events_and_restore(
        self, tmp_path: Path
    ) -> None:
        d1, d2 = tmp_path / "flow_crew_1", tmp_path / "flow_crew_2"
        shared_agent = Agent(
            role="shared",
            goal="g",
            backstory="b",
            llm=_BarrierStubLLM(async_arrivals=2),
        )
        events = [
            "task_completed",
            "llm_call_completed",
            "agent_execution_completed",
        ]
        crew_1 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="a1", description="da1", expected_output="e", agent=shared_agent),
                Task(name="a2", description="da2", expected_output="e", agent=shared_agent),
            ],
            verbose=False,
            checkpoint=CheckpointConfig(location=str(d1), on_events=events),
        )
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="b1", description="db1", expected_output="e", agent=shared_agent),
                Task(name="b2", description="db2", expected_output="e", agent=shared_agent),
            ],
            verbose=False,
            checkpoint=CheckpointConfig(location=str(d2), on_events=events),
        )

        class _ParallelCrewsFlow(Flow):
            @start()
            async def run_both(self) -> None:
                await asyncio.gather(crew_1.akickoff(), crew_2.akickoff())

        await _ParallelCrewsFlow().akickoff()

        cp1 = self._read_checkpoints(d1)
        cp2 = self._read_checkpoints(d2)
        assert sorted(data["trigger"] for _, data in cp1) == sorted(events * 2)
        assert sorted(data["trigger"] for _, data in cp2) == sorted(events * 2)

        for _, data in cp1:
            idx = data["source_entity_index"]
            assert idx is not None
            assert [t["name"] for t in data["entities"][idx]["tasks"]] == ["a1", "a2"]
        for _, data in cp2:
            idx = data["source_entity_index"]
            assert idx is not None
            assert [t["name"] for t in data["entities"][idx]["tasks"]] == ["b1", "b2"]

        first_task_cp1 = next(
            path for path, data in cp1 if data["trigger"] == "task_completed"
        )
        first_task_cp2 = next(
            path for path, data in cp2 if data["trigger"] == "task_completed"
        )
        restored_1 = Crew.from_checkpoint(
            CheckpointConfig(restore_from=str(first_task_cp1))
        )
        restored_2 = Crew.from_checkpoint(
            CheckpointConfig(restore_from=str(first_task_cp2))
        )
        assert [t.name for t in restored_1.tasks] == ["a1", "a2"]
        assert restored_1.tasks[0].output is not None
        assert restored_1.tasks[1].output is None
        assert [t.name for t in restored_2.tasks] == ["b1", "b2"]
        assert restored_2.tasks[0].output is not None
        assert restored_2.tasks[1].output is None

    @pytest.mark.asyncio
    async def test_concurrent_crews_preserve_agent_opt_out(
        self, tmp_path: Path
    ) -> None:
        d1, d2 = tmp_path / "crew_1", tmp_path / "crew_2"
        shared_agent = Agent(
            role="shared",
            goal="g",
            backstory="b",
            llm=_BarrierStubLLM(async_arrivals=2),
            checkpoint=False,
        )
        crew_1 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="t1", description="d1", expected_output="e", agent=shared_agent)
            ],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d1), on_events=["task_completed"]
            ),
        )
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[
                Task(name="t2", description="d2", expected_output="e", agent=shared_agent)
            ],
            verbose=False,
            checkpoint=CheckpointConfig(
                location=str(d2), on_events=["task_completed"]
            ),
        )

        await asyncio.gather(crew_1.akickoff(), crew_2.akickoff())

        assert self._read_checkpoints(d1) == []
        assert self._read_checkpoints(d2) == []

    def test_find_checkpoint_and_owning_entity_resolve_via_state_after_crew_clobber(
        self, tmp_path: Path
    ) -> None:
        from crewai.state.checkpoint_listener import _owning_entity

        shared_agent = Agent(role="shared", goal="g", backstory="b")
        t1 = Task(name="t1", description="d", expected_output="e", agent=shared_agent)
        t2 = Task(name="t2", description="d", expected_output="e", agent=shared_agent)
        crew_1 = Crew(agents=[shared_agent], tasks=[t1], checkpoint=None)
        crew_2 = Crew(
            agents=[shared_agent],
            tasks=[t2],
            checkpoint=CheckpointConfig(location=str(tmp_path / "crew_2")),
        )
        # Simulate crew_2 clobbering shared_agent.crew while crew_1 owns state_1.
        shared_agent.crew = crew_2
        state_1 = RuntimeState(root=[crew_1])

        assert _owning_entity(t1, state_1) is crew_1
        assert _owning_entity(shared_agent, state_1) is crew_1
        # Must NOT fall back to shared_agent.crew (crew_2) when crew_1 has no checkpoint.
        assert _find_checkpoint(t1, state_1) is None
        assert _find_checkpoint(shared_agent, state_1) is None

        # And when crew_1 DOES have a checkpoint config, it resolves to crew_1's config.
        cfg_1 = CheckpointConfig(location=str(tmp_path / "crew_1"))
        crew_1.checkpoint = cfg_1
        assert _find_checkpoint(t1, state_1) is cfg_1
        assert _find_checkpoint(shared_agent, state_1) is cfg_1
