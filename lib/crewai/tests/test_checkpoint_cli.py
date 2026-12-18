"""Tests for checkpoint CLI commands."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from crewai_cli.checkpoint_cli import (
    _info_json_file,
    _info_json_latest,
    _list_json,
    _parse_checkpoint_json,
    _parse_duration,
    _prune_json,
    _prune_sqlite,
    _resolve_checkpoint,
    _task_list_from_meta,
    diff_checkpoints,
    prune_checkpoints,
    resume_checkpoint,
)
from crewai.llms.base_llm import BaseLLM
from crewai.state.provider.json_provider import JsonProvider


def _make_checkpoint_data(
    tasks_completed: int = 2,
    tasks_total: int = 4,
    trigger: str = "task_completed",
    branch: str = "main",
    parent_id: str | None = None,
    entity_type: str = "crew",
    name: str = "test_crew",
    inputs: dict[str, Any] | None = None,
) -> str:
    tasks: list[dict[str, Any]] = []
    for i in range(tasks_total):
        t: dict[str, Any] = {
            "description": f"Task {i + 1} description",
            "expected_output": f"Output {i + 1}",
        }
        if i < tasks_completed:
            t["output"] = {"raw": f"Result of task {i + 1}"}
        else:
            t["output"] = None
        tasks.append(t)

    data: dict[str, Any] = {
        "entities": [
            {
                "entity_type": entity_type,
                "name": name,
                "id": "abc12345-1234-1234-1234-abcdef012345",
                "tasks": tasks,
                "agents": [],
                "checkpoint_inputs": inputs or {},
            }
        ],
        "event_record": {"nodes": {f"node_{i}": {} for i in range(3)}},
        "trigger": trigger,
        "branch": branch,
        "parent_id": parent_id,
    }
    return json.dumps(data)


def _write_json_checkpoint(
    base_dir: str,
    branch: str = "main",
    name: str | None = None,
    data: str | None = None,
    tasks_completed: int = 2,
    inputs: dict[str, Any] | None = None,
) -> str:
    branch_dir = os.path.join(base_dir, branch)
    os.makedirs(branch_dir, exist_ok=True)
    if name is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        name = f"{ts}_abcd1234_p-none.json"
    path = os.path.join(branch_dir, name)
    if data is None:
        data = _make_checkpoint_data(tasks_completed=tasks_completed, inputs=inputs)
    with open(path, "w") as f:
        f.write(data)
    return path


def _create_sqlite_checkpoint(
    db_path: str,
    checkpoint_id: str | None = None,
    data: str | None = None,
    tasks_completed: int = 2,
    branch: str = "main",
    inputs: dict[str, Any] | None = None,
) -> str:
    if checkpoint_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        checkpoint_id = f"{ts}_abcd1234"
    if data is None:
        data = _make_checkpoint_data(
            tasks_completed=tasks_completed, branch=branch, inputs=inputs
        )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS checkpoints (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                parent_id TEXT,
                branch TEXT NOT NULL DEFAULT 'main',
                data JSONB NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO checkpoints (id, created_at, parent_id, branch, data) "
            "VALUES (?, ?, ?, ?, jsonb(?))",
            (checkpoint_id, checkpoint_id.split("_")[0], None, branch, data),
        )
        conn.commit()
    conn.close()
    return checkpoint_id


class TestParseDuration:
    def test_days(self) -> None:
        assert _parse_duration("7d") == timedelta(days=7)

    def test_hours(self) -> None:
        assert _parse_duration("24h") == timedelta(hours=24)

    def test_minutes(self) -> None:
        assert _parse_duration("30m") == timedelta(minutes=30)

    def test_invalid_raises(self) -> None:
        with pytest.raises(Exception):
            _parse_duration("abc")

    def test_no_unit_raises(self) -> None:
        with pytest.raises(Exception):
            _parse_duration("7")


class TestResolveCheckpoint:
    def test_json_latest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(d, name="20260101T000000_aaaa1111_p-none.json")
            time.sleep(0.01)
            path2 = _write_json_checkpoint(
                d, name="20260102T000000_bbbb2222_p-none.json", tasks_completed=3
            )
            meta = _resolve_checkpoint(d, None)
            assert meta is not None
            assert meta["path"] == path2

    def test_json_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(d, name="20260101T000000_aaaa1111_p-none.json")
            _write_json_checkpoint(d, name="20260102T000000_bbbb2222_p-none.json")
            meta = _resolve_checkpoint(d, "aaaa1111")
            assert meta is not None
            assert "aaaa1111" in meta["name"]

    def test_json_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(d)
            assert _resolve_checkpoint(d, "nonexistent") is None

    def test_json_location_with_glob_characters(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            location = os.path.join(d, "runs[1]")
            path = _write_json_checkpoint(
                location, name="20260101T000000_aaaa1111_p-none.json"
            )
            # As a glob pattern, "runs[1]" matches this directory instead
            _write_json_checkpoint(
                os.path.join(d, "runs1"), name="20260102T000000_bbbb2222_p-none.json"
            )
            assert [item["path"] for item in _list_json(location)] == [path]
            meta = _resolve_checkpoint(location, None)
            assert meta is not None
            assert meta["path"] == path
            meta = _resolve_checkpoint(location, "aaaa1111")
            assert meta is not None
            assert meta["path"] == path

    def test_sqlite_latest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            _create_sqlite_checkpoint(db_path, "20260101T000000_aaaa1111")
            _create_sqlite_checkpoint(
                db_path, "20260102T000000_bbbb2222", tasks_completed=3
            )
            meta = _resolve_checkpoint(db_path, None)
            assert meta is not None
            assert "bbbb2222" in meta["name"]

    def test_sqlite_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            _create_sqlite_checkpoint(db_path, "20260101T000000_aaaa1111")
            _create_sqlite_checkpoint(db_path, "20260102T000000_bbbb2222")
            meta = _resolve_checkpoint(db_path, "20260101T000000_aaaa1111")
            assert meta is not None
            assert "aaaa1111" in meta["name"]

    def test_sqlite_partial_id(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            _create_sqlite_checkpoint(db_path, "20260101T000000_aaaa1111")
            _create_sqlite_checkpoint(db_path, "20260102T000000_bbbb2222")
            meta = _resolve_checkpoint(db_path, "aaaa1111")
            assert meta is not None
            assert "aaaa1111" in meta["name"]

    def test_nonexistent(self) -> None:
        assert _resolve_checkpoint("/nonexistent/path", None) is None


class TestNonAsciiJsonCheckpoint:
    """JSON checkpoints are UTF-8 on disk; the CLI readers must decode them as such.

    ``JsonProvider`` writes checkpoints with ``encoding="utf-8"`` and the runtime
    serialises non-ASCII text verbatim, so readers that rely on the platform
    default encoding break on Windows (cp1252) for any non-ASCII checkpoint.
    """

    # "Đ" (U+0110) encodes to 0xC4 0x90; 0x90 is undefined in cp1252, so a
    # locale-dependent read fails loudly instead of silently producing mojibake.
    _NAME = "Đội ngũ phân tích"

    def _write_checkpoint(self, base_dir: str) -> str:
        """Write a UTF-8 checkpoint whose entity name is non-ASCII, as the runtime does."""
        data = json.loads(_make_checkpoint_data(name=self._NAME))
        raw = json.dumps(data, ensure_ascii=False)
        return JsonProvider().checkpoint(raw, base_dir, branch="main")

    def test_info_json_file_reads_utf8(self, tmp_path: Any) -> None:
        """``_info_json_file`` decodes a non-ASCII checkpoint on any platform."""
        path = self._write_checkpoint(str(tmp_path))
        meta = _info_json_file(path)
        assert meta["entities"][0]["name"] == self._NAME

    def test_info_json_latest_reads_utf8(self, tmp_path: Any) -> None:
        """``_info_json_latest`` decodes the newest non-ASCII checkpoint."""
        self._write_checkpoint(str(tmp_path))
        meta = _info_json_latest(str(tmp_path))
        assert meta is not None
        assert meta["entities"][0]["name"] == self._NAME

    def test_list_json_reads_utf8(self, tmp_path: Any) -> None:
        """``_list_json`` lists a non-ASCII checkpoint with its real size and entities."""
        self._write_checkpoint(str(tmp_path))
        results = _list_json(str(tmp_path))
        assert len(results) == 1
        assert results[0]["size"] > 0
        assert results[0]["entities"][0]["name"] == self._NAME


class TestTaskListFromMeta:
    def test_flattens_tasks(self) -> None:
        data = _make_checkpoint_data(tasks_completed=2, tasks_total=3)
        meta = _parse_checkpoint_json(data, "test")
        tasks = _task_list_from_meta(meta)
        assert len(tasks) == 3
        assert tasks[0]["completed"] is True
        assert tasks[2]["completed"] is False

    def test_empty_entities(self) -> None:
        assert _task_list_from_meta({"entities": []}) == []


class TestDiffCheckpoints:
    def test_diff_shows_status_change(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(
                d, name="20260101T000000_aaaa1111_p-none.json", tasks_completed=1
            )
            _write_json_checkpoint(
                d, name="20260102T000000_bbbb2222_p-none.json", tasks_completed=3
            )
            diff_checkpoints(d, "aaaa1111", "bbbb2222")
            out = capsys.readouterr().out
            assert "---" in out
            assert "+++" in out
            assert "status:" in out or "pending -> done" in out

    def test_diff_shows_output_change(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            data1 = _make_checkpoint_data(tasks_completed=2)
            data2 = json.loads(data1)
            data2["entities"][0]["tasks"][0]["output"]["raw"] = "Updated result"
            _write_json_checkpoint(
                d,
                name="20260101T000000_aaaa1111_p-none.json",
                data=json.dumps(json.loads(data1)),
            )
            _write_json_checkpoint(
                d,
                name="20260102T000000_bbbb2222_p-none.json",
                data=json.dumps(data2),
            )
            diff_checkpoints(d, "aaaa1111", "bbbb2222")
            out = capsys.readouterr().out
            assert "output:" in out

    def test_diff_not_found(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(d, name="20260101T000000_aaaa1111_p-none.json")
            diff_checkpoints(d, "aaaa1111", "nonexistent")
            out = capsys.readouterr().out
            assert "not found" in out

    def test_diff_input_change(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(
                d,
                name="20260101T000000_aaaa1111_p-none.json",
                inputs={"topic": "AI"},
            )
            _write_json_checkpoint(
                d,
                name="20260102T000000_bbbb2222_p-none.json",
                inputs={"topic": "ML"},
            )
            diff_checkpoints(d, "aaaa1111", "bbbb2222")
            out = capsys.readouterr().out
            assert "Inputs:" in out
            assert "AI" in out
            assert "ML" in out


class TestPruneJson:
    def test_keep_n(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for i in range(5):
                _write_json_checkpoint(
                    d, name=f"2026010{i + 1}T000000_aaa{i}1111_p-none.json"
                )
                time.sleep(0.01)
            deleted = _prune_json(d, keep=2, older_than=None)
            assert deleted == 3
            remaining = []
            for root, _, files in os.walk(d):
                remaining.extend(files)
            assert len(remaining) == 2

    def test_older_than(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            old_path = _write_json_checkpoint(
                d, name="20250101T000000_old01111_p-none.json"
            )
            os.utime(old_path, (0, 0))
            _write_json_checkpoint(d, name="20990101T000000_new01111_p-none.json")
            deleted = _prune_json(d, keep=None, older_than=timedelta(days=1))
            assert deleted == 1

    def test_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            assert _prune_json(d, keep=2, older_than=None) == 0

    def test_removes_empty_branch_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = _write_json_checkpoint(
                d,
                branch="feature",
                name="20260101T000000_aaaa1111_p-none.json",
            )
            os.utime(path, (0, 0))
            _prune_json(d, keep=None, older_than=timedelta(days=1))
            assert not os.path.exists(os.path.join(d, "feature"))

    def test_location_with_glob_characters(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            location = os.path.join(d, "runs[1]")
            path = _write_json_checkpoint(
                location, name="20260101T000000_aaaa1111_p-none.json"
            )
            # As a glob pattern, "runs[1]" matches this directory instead
            others = [
                _write_json_checkpoint(
                    os.path.join(d, "runs1"),
                    name=f"2026010{i + 2}T000000_bbbb{i}222_p-none.json",
                )
                for i in range(2)
            ]
            prune_checkpoints(location, keep=0, older_than=None, dry_run=True)
            assert "Would prune from 1 checkpoint(s)" in capsys.readouterr().out
            assert _prune_json(location, keep=0, older_than=None) == 1
            assert not os.path.exists(path)
            assert all(os.path.exists(other) for other in others)


class TestPruneSqlite:
    def test_keep_n(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            for i in range(5):
                _create_sqlite_checkpoint(
                    db_path, f"2026010{i + 1}T000000_aaa{i}1111"
                )
            deleted = _prune_sqlite(db_path, keep=2, older_than=None)
            assert deleted == 3
            with sqlite3.connect(db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
            conn.close()
            assert count == 2

    def test_older_than(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            _create_sqlite_checkpoint(db_path, "20200101T000000_old01111")
            _create_sqlite_checkpoint(db_path, "20990101T000000_new01111")
            deleted = _prune_sqlite(db_path, keep=None, older_than=timedelta(days=1))
            assert deleted >= 1
            with sqlite3.connect(db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
            conn.close()
            assert count >= 1


class TestPruneCommand:
    def test_no_options_shows_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            prune_checkpoints(d, keep=None, older_than=None)
            out = capsys.readouterr().out
            assert "Specify" in out

    def test_dry_run_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            _write_json_checkpoint(d)
            prune_checkpoints(d, keep=1, older_than=None, dry_run=True)
            out = capsys.readouterr().out
            assert "Would prune" in out

    def test_dry_run_applies_keep_and_older_than(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            now = time.time()
            paths = []
            for index in range(3):
                path = _write_json_checkpoint(
                    d,
                    name=f"2026010{index + 1}T000000_aaaa111{index}_p-none.json",
                )
                stamp = now - index
                os.utime(path, (stamp, stamp))
                paths.append(path)

            prune_checkpoints(d, keep=2, older_than="7d", dry_run=True)

            assert "Would prune from 1 checkpoint(s)" in capsys.readouterr().out
            assert all(os.path.exists(path) for path in paths)

    def test_dry_run_sqlite_keep_leaves_rows(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            for index in range(3):
                _create_sqlite_checkpoint(db_path, f"2026010{index + 1}T000000_aaa{index}1111")

            prune_checkpoints(db_path, keep=1, older_than=None, dry_run=True)

            assert "Would prune from 2 checkpoint(s)" in capsys.readouterr().out
            with sqlite3.connect(db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
            conn.close()
            assert count == 3

    def test_dry_run_sqlite_applies_age_before_keep(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            db_path = os.path.join(d, "test.db")
            _create_sqlite_checkpoint(db_path, "20200101T000000_old01111")
            _create_sqlite_checkpoint(db_path, "20990101T000000_mid01111")
            _create_sqlite_checkpoint(db_path, "20990102T000000_new01111")

            prune_checkpoints(db_path, keep=1, older_than="1d", dry_run=True)

            assert "Would prune from 2 checkpoint(s)" in capsys.readouterr().out
            with sqlite3.connect(db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
            conn.close()
            assert count == 3

    def test_not_found(self, capsys: pytest.CaptureFixture[str]) -> None:
        prune_checkpoints("/nonexistent", keep=1, older_than=None)
        out = capsys.readouterr().out
        assert "Not a directory" in out


class TestResumeCheckpoint:
    def test_not_found(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            resume_checkpoint(d, "nonexistent")
            out = capsys.readouterr().out
            assert "not found" in out

    def test_no_checkpoints(self, capsys: pytest.CaptureFixture[str]) -> None:
        with tempfile.TemporaryDirectory() as d:
            resume_checkpoint(d, None)
            out = capsys.readouterr().out
            assert "No checkpoints" in out


class TestDiscoverabilityMessage:
    def test_checkpoint_listener_logs_resume_hint(self) -> None:
        from crewai.state.checkpoint_listener import _do_checkpoint
        from crewai.state.runtime import RuntimeState

        state = MagicMock(spec=RuntimeState)
        state.root = []
        state.model_dump.return_value = {"entities": [], "event_record": {"nodes": {}}}
        state._parent_id = None
        state._branch = "main"

        cfg = MagicMock()
        cfg.location = "/tmp/cp"
        cfg.max_checkpoints = None
        cfg.provider.checkpoint.return_value = "/tmp/cp/main/20260101T000000_test1234_p-none.json"
        cfg.provider.extract_id.return_value = "20260101T000000_test1234"

        with (
            patch("crewai.state.checkpoint_listener._prepare_entities"),
            patch("crewai.state.checkpoint_listener.logger") as mock_logger,
        ):
            _do_checkpoint(state, cfg)

        cfg.provider.extract_id.assert_called_once()
        mock_logger.info.assert_called_once()
        logged: str = mock_logger.info.call_args[0][0]
        assert "crewai checkpoint resume" in logged
        assert "20260101T000000_test1234" in logged



class _StubLLM(BaseLLM):
    """Answers each call with a numbered reply and records what it was sent.

    Call number ``stop_at`` raises KeyboardInterrupt, as Ctrl+C mid-message.
    """

    def __init__(self, reply: str = "reply", stop_at: int | None = None) -> None:
        super().__init__(model="stub")
        self.reply = reply
        self.stop_at = stop_at
        self.calls: list[Any] = []

    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        self._emit_call_started_event(
            messages=messages,
            from_agent=kwargs.get("from_agent"),
            from_task=kwargs.get("from_task"),
        )
        self.calls.append(messages)
        if len(self.calls) == self.stop_at:
            raise KeyboardInterrupt
        return f"Final Answer: {self.reply}#{len(self.calls)}"

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 4096


# A project whose `kickoff` script defines a conversational flow. Resuming
# its checkpoint needs the class, which the checkpoint does not store.
_CHAT_PROJECT_MAIN = """
from crewai.flow import ConversationConfig, ConversationState, Flow
from unittest.mock import MagicMock

llm = MagicMock()
llm.call.side_effect = lambda *a, **k: f"reply#{llm.call.call_count}"


@ConversationConfig(llm=llm)
class Chat(Flow[ConversationState]):
    conversational = True


def kickoff() -> None:
    Chat().chat()
"""


def _written(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    paths = sorted(directory.rglob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    return [(path, json.loads(path.read_text())) for path in paths]


def _turns(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    return [
        (path, data)
        for path, data in _written(directory)
        if data.get("trigger") == "conversation_turn_completed"
    ]


def _checkpoint_id(path: Path) -> str:
    return path.stem.split("_p-", 1)[0]


def _conversation(data: dict[str, Any]) -> list[str]:
    """The messages of the conversation a checkpoint holds."""
    return next(
        [m["content"] for m in entity["checkpoint_state"]["messages"]]
        for entity in data["entities"]
        if entity.get("entity_type") == "flow"
        and "messages" in (entity.get("checkpoint_state") or {})
    )


def _resume(location: Path, checkpoint_id: str | None, stdin: str) -> Any:
    from click.testing import CliRunner
    from crewai_cli.cli import crewai

    args = ["checkpoint", "--location", str(location), "resume"]
    if checkpoint_id:
        args.append(checkpoint_id)
    return CliRunner().invoke(crewai, args, input=stdin)


@pytest.fixture
def fresh_runtime_state() -> None:
    from crewai.events.event_bus import crewai_event_bus

    crewai_event_bus.reset_runtime_state()


@pytest.fixture
def restored_agents_use(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Give agents restored from a checkpoint a stub LLM.

    A checkpoint keeps an LLM's model name, not a test stub's class.
    """
    from crewai import Agent

    restore = Agent.from_checkpoint.__func__  # type: ignore[attr-defined]

    def use(llm: BaseLLM) -> None:
        def from_checkpoint(cls: type[Agent], config: Any) -> Agent:
            agent = restore(cls, config)
            agent.llm = llm
            return agent

        monkeypatch.setattr(Agent, "from_checkpoint", classmethod(from_checkpoint))

    return use


def _conversational_agent(location: Path, llm: BaseLLM | None = None) -> Any:
    from crewai import Agent
    from crewai.state.checkpoint_config import CheckpointConfig

    return Agent(
        role="helper",
        goal="help",
        backstory="b",
        llm=llm or _StubLLM(),
        conversational=True,
        checkpoint=CheckpointConfig(location=str(location)),
    )


@pytest.mark.usefixtures("fresh_runtime_state")
class TestResumeConversation:
    @pytest.fixture
    def chat_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[Any]:
        """A flow project in the working directory; yields its main module."""
        import importlib
        import sys
        import uuid

        module_name = f"chat_main_{uuid.uuid4().hex}"
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / f"{module_name}.py").write_text(_CHAT_PROJECT_MAIN)
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "chat"\n\n[project.scripts]\n'
            f'kickoff = "{module_name}:kickoff"\n'
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "path", [str(tmp_path / "src"), *sys.path])
        yield importlib.import_module(module_name)
        sys.modules.pop(module_name, None)

    def test_conversational_flow_continues_the_conversation(
        self, tmp_path: Path, chat_project: Any
    ) -> None:
        from crewai.state.checkpoint_config import CheckpointConfig

        location = tmp_path / "cp"
        flow = chat_project.Chat(checkpoint=CheckpointConfig(location=str(location)))
        flow.handle_turn("one")
        after_one = _turns(location)[0][0]
        flow.handle_turn("two")
        before = {path for path, _ in _written(location)}

        result = _resume(location, _checkpoint_id(after_one), "two again\nexit\n")

        assert result.exit_code == 0, result.output
        assert "You: one" in result.output
        assert "Assistant: reply#1" in result.output
        assert "You: two\n" not in result.output
        new_turns = [data for path, data in _turns(location) if path not in before]
        assert [_conversation(data) for data in new_turns] == [
            ["one", "reply#1", "two again", "reply#3"]
        ]

    def test_conversational_flow_outside_its_project_says_where_to_resume(
        self, tmp_path: Path, chat_project: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from crewai.state.checkpoint_config import CheckpointConfig

        location = tmp_path / "cp"
        flow = chat_project.Chat(checkpoint=CheckpointConfig(location=str(location)))
        flow.handle_turn("one")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        result = _resume(location, None, "")

        assert result.exit_code != 0
        assert "flow's project" in result.output

    def test_conversational_agent_continues_the_conversation(
        self, tmp_path: Path, restored_agents_use: Any
    ) -> None:
        location = tmp_path / "cp"
        agent = _conversational_agent(location)
        agent.handle_turn("hi")
        after_hi = _turns(location)[0][0]
        agent.handle_turn("again")
        before = {path for path, _ in _written(location)}
        restored_agents_use(_StubLLM(reply="resumed"))

        result = _resume(location, _checkpoint_id(after_hi), "more\nexit\n")

        assert result.exit_code == 0, result.output
        assert "You: hi" in result.output
        assert "Assistant: reply#1" in result.output
        assert "You: again" not in result.output
        assert "Assistant: resumed#1" in result.output
        new_turns = [data for path, data in _turns(location) if path not in before]
        assert [_conversation(data) for data in new_turns] == [
            ["hi", "reply#1", "more", "resumed#1"]
        ]

    def test_turn_stopped_mid_message_resumes_from_the_last_finished_turn(
        self, tmp_path: Path, restored_agents_use: Any
    ) -> None:
        location = tmp_path / "cp"
        agent = _conversational_agent(location, _StubLLM(stop_at=2))
        agent.handle_turn("hi")
        with pytest.raises(KeyboardInterrupt):
            agent.handle_turn("write an essay")
        stopped = _written(location)[-1][0]
        before = {path for path, _ in _written(location)}
        restored_agents_use(_StubLLM(reply="restored"))

        result = _resume(location, _checkpoint_id(stopped), "other\nexit\n")

        assert result.exit_code == 0, result.output
        assert "turn that did not finish" in result.output
        new_turns = [data for path, data in _turns(location) if path not in before]
        assert [_conversation(data) for data in new_turns] == [
            ["hi", "reply#1", "other", "restored#1"]
        ]

    def test_conversation_stopped_in_its_first_turn_has_nothing_to_resume(
        self, tmp_path: Path
    ) -> None:
        location = tmp_path / "cp"
        agent = _conversational_agent(location, _StubLLM(stop_at=1))
        with pytest.raises(KeyboardInterrupt):
            agent.handle_turn("hi")
        before = [path for path, _ in _written(location)]

        result = _resume(location, None, "")

        assert before
        assert "Nothing to resume" in result.output
        assert [path for path, _ in _written(location)] == before

    def test_tui_fork_continues_the_conversation_on_the_fork_branch(
        self,
        tmp_path: Path,
        restored_agents_use: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import asyncio
        import io
        import sys

        from crewai_cli import checkpoint_tui

        location = tmp_path / "cp"
        _conversational_agent(location).handle_turn("hi")
        after_hi = _turns(location)[0][0]
        restored_agents_use(_StubLLM(reply="forked"))

        async def pick_fork(app: Any) -> Any:
            entry = _info_json_file(str(after_hi))
            return (str(after_hi), "fork", None, None, "agent", entry)

        monkeypatch.setattr(checkpoint_tui.CheckpointTUI, "run_async", pick_fork)
        monkeypatch.setattr(sys, "stdin", io.StringIO("other\nexit\n"))
        asyncio.run(checkpoint_tui._run_checkpoint_tui_async(str(location)))

        forked = [data for path, data in _turns(location) if path != after_hi]
        assert [data["branch"].startswith("fork/") for data in forked] == [True]
        assert _conversation(forked[0]) == ["hi", "reply#1", "other", "forked#1"]


    def test_tui_shows_each_conversation_checkpoint(self, tmp_path: Path) -> None:
        import asyncio

        from crewai_cli.checkpoint_tui import CheckpointTUI
        from textual.widgets import Static, Tree

        location = tmp_path / "cp"
        _conversational_agent(location).handle_turn("hi")

        async def select_each_checkpoint() -> list[str]:
            app = CheckpointTUI(location=str(location))
            details: list[str] = []
            async with app.run_test() as pilot:
                tree: Tree[Any] = app.query_one(Tree)
                pending = list(tree.root.children)
                while pending:
                    node = pending.pop(0)
                    node.expand()
                    pending.extend(node.children)
                    if node.data is None:
                        continue
                    tree.select_node(node)
                    await pilot.pause()
                    details.append(" ".join(str(s.content) for s in app.query(Static)))
            return details

        details = asyncio.run(select_each_checkpoint())

        assert len(details) == len(_written(location))
        assert any("messages" in detail for detail in details)


@pytest.mark.usefixtures("fresh_runtime_state")
class TestResumeAgentKickoff:
    def _kickoff(self, location: Path, events: list[str]) -> None:
        from crewai import Agent
        from crewai.state.checkpoint_config import CheckpointConfig

        Agent(
            role="answerer",
            goal="answer",
            backstory="b",
            llm=_StubLLM(),
            checkpoint=CheckpointConfig(location=str(location), on_events=events),
        ).kickoff("what is 2+2?")

    def test_agent_caught_mid_run_resumes_its_kickoff(
        self, tmp_path: Path, restored_agents_use: Any
    ) -> None:
        self._kickoff(tmp_path, ["llm_call_started"])
        resumed = _StubLLM(reply="resumed")
        restored_agents_use(resumed)

        result = _resume(tmp_path, None, "")

        assert result.exit_code == 0, result.output
        assert "Result: resumed#1" in result.output
        assert "Conversation so far" not in result.output
        assert "what is 2+2?" in str(resumed.calls[0])

    def test_finished_agent_is_not_run_again(
        self, tmp_path: Path, restored_agents_use: Any
    ) -> None:
        self._kickoff(tmp_path, ["lite_agent_execution_completed"])
        resumed = _StubLLM(reply="resumed")
        restored_agents_use(resumed)

        result = _resume(tmp_path, None, "")

        assert result.exit_code == 0, result.output
        assert "Nothing to resume" in result.output
        assert resumed.calls == []
