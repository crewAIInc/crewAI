"""Memory builds its storage backend on first use, not at construction."""

from __future__ import annotations

from collections.abc import Iterator
import copy
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any
from unittest.mock import MagicMock

from crewai_core.paths import user_data_dir
import pytest

from crewai import Agent, Crew, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.memory_events import (
    MemoryRetrievalFailedEvent,
    MemorySaveFailedEvent,
)
from crewai.flow.flow import Flow, start
import crewai.memory.storage.factory as factory
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory


def _embed(texts: list[str]) -> list[list[float]]:
    return [[0.1] * 8 for _ in texts]


class _ListStorage:
    """In-memory backend covering what remember/recall/close touch."""

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []
        self.closed = False

    def save(self, records: list[MemoryRecord]) -> None:
        self.records.extend(records)

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        hits = [
            (r, 1.0)
            for r in self.records
            if scope_prefix is None or r.scope.startswith(scope_prefix)
        ]
        return hits[:limit]

    def close(self) -> None:
        self.closed = True


class _CountingFactory:
    """Records every spec it is asked for and returns a fresh backend each call."""

    def __init__(self, delay: float = 0.0) -> None:
        self.specs: list[str] = []
        self.built: list[_ListStorage] = []
        self._delay = delay

    def __call__(self, spec: str) -> _ListStorage:
        self.specs.append(spec)
        time.sleep(self._delay)
        backend = _ListStorage()
        self.built.append(backend)
        return backend


@pytest.fixture(autouse=True)
def restore_factory() -> Iterator[None]:
    original = factory._factory
    factory.set_memory_storage_factory(None)
    yield
    factory.set_memory_storage_factory(original)


_CONSTRUCT_FLOW = textwrap.dedent(
    """
    import sys

    from crewai.flow.flow import Flow, start
    from crewai.memory.memory_scope import MemoryScope
    from crewai.memory.unified_memory import Memory


    class ResearchFlow(Flow):
        @start()
        def begin(self):
            return "done"


    flow = ResearchFlow()
    # Same shape as the checkpoint-restore rebind in the Flow runtime.
    MemoryScope(root_path="/restored").bind(Memory())
    print(type(flow.memory).__name__, "lancedb" in sys.modules)
    """
)


def test_constructing_a_flow_writes_no_storage_and_skips_lancedb(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "storage"
    env = {
        **os.environ,
        "CREWAI_STORAGE_DIR": str(storage_dir),
        "CREWAI_DISABLE_TELEMETRY": "true",
        "OTEL_SDK_DISABLED": "true",
        "CREWAI_TRACING_ENABLED": "false",
    }

    # A subprocess, so no lancedb import from another test can leak in.
    result = subprocess.run(
        [sys.executable, "-c", _CONSTRUCT_FLOW],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1].split() == ["Memory", "False"]
    written = sorted(storage_dir.rglob("*")) if storage_dir.exists() else []
    assert written == []


def test_factory_registered_before_construction_is_used_after_unregistering() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    factory.set_memory_storage_factory(None)

    assert make.specs == []

    # crewAI-enterprise's memory endpoints read the backend this way.
    backend = getattr(mem, "_storage", None)

    assert make.specs == ["lancedb"]
    assert backend is make.built[0]
    assert mem._storage is backend


def test_factory_registered_after_construction_is_not_used(tmp_path: Path) -> None:
    mem = Memory(storage=str(tmp_path / "db"))
    late = _CountingFactory()
    factory.set_memory_storage_factory(late)

    backend = mem._storage

    assert late.specs == []
    assert isinstance(backend, LanceDBStorage)


def test_concurrent_first_use_builds_exactly_one_backend() -> None:
    make = _CountingFactory(delay=0.05)
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    threads_count = 16
    barrier = threading.Barrier(threads_count)
    seen: list[object] = []

    def first_use() -> None:
        barrier.wait()
        seen.append(mem._storage)

    threads = [threading.Thread(target=first_use) for _ in range(threads_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert make.specs == ["lancedb"]
    assert len(seen) == threads_count
    assert all(backend is make.built[0] for backend in seen)


def test_a_deep_copy_builds_the_backend_and_owns_a_copy_of_it() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")

    deep = copy.deepcopy(mem)
    copied_backend = deep._storage
    deep.close()

    assert make.specs == ["lancedb"]
    assert copied_backend is not mem._storage
    assert copied_backend.closed is True
    assert mem._storage.closed is False


def test_closing_a_deep_copy_made_after_first_use_leaves_the_original_open() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    original = mem._storage

    deep = copy.deepcopy(mem)
    deep.close()

    assert mem._storage is original
    assert original.closed is False
    assert make.specs == ["lancedb"]


def test_a_backend_that_cannot_be_copied_is_shared_by_deep_copies() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    original = mem._storage
    original.lock = threading.Lock()  # not deep-copyable, like a live client

    deep = copy.deepcopy(mem)

    assert deep._storage is original
    assert make.specs == ["lancedb"]


def test_a_shallow_copy_shares_the_backend() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    shallow = mem.model_copy()

    backend = shallow._storage

    assert mem._storage is backend
    assert make.specs == ["lancedb"]


def test_flows_sharing_a_class_level_memory_see_each_others_writes(
    tmp_path: Path,
) -> None:
    # Each Flow deep-copies a class-level Memory; the copies meet in LanceDB.
    shared = Memory(storage=str(tmp_path / "db"), llm=MagicMock(), embedder=_embed)

    class NotesFlow(Flow):
        memory: Memory | None = shared

        @start()
        def begin(self) -> str:
            return "done"

    writer, reader = NotesFlow(), NotesFlow()
    assert isinstance(writer.memory, Memory)
    assert isinstance(reader.memory, Memory)
    reader.memory.recall("launch", scope="/notes", depth="shallow")
    writer.memory.remember(
        "The launch is on Friday.", scope="/notes", categories=["plan"], importance=0.5
    )

    matches = reader.memory.recall("launch", scope="/notes", depth="shallow")

    assert [m.record.content for m in matches] == ["The launch is on Friday."]


def test_a_backend_build_attribute_error_surfaces_through_getattr() -> None:
    specs: list[str] = []

    def make(spec: str) -> _ListStorage:
        specs.append(spec)
        raise AttributeError("backend attr missing")

    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")

    # crewAI-enterprise reads the backend with getattr(memory, "_storage", None).
    with pytest.raises(RuntimeError, match="could not be built: backend attr missing"):
        getattr(mem, "_storage", None)

    assert specs == ["lancedb"]


def test_assigning_storage_replaces_the_backend_without_building_one() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    backend = _ListStorage()

    mem._storage = backend

    assert mem._storage is backend
    assert make.specs == []


class _RecordingView:
    """Wraps a backend the way a caller narrowing memory to one user does."""

    def __init__(self, inner: _ListStorage) -> None:
        self.inner = inner
        self.saved: list[MemoryRecord] = []

    def save(self, records: list[MemoryRecord]) -> None:
        self.saved.extend(records)
        self.inner.save(records)

    def __getattr__(self, name: str) -> Any:
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def test_wrapping_the_built_backend_and_assigning_it_back_routes_through_it() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    embedder = MagicMock(side_effect=_embed)
    mem = Memory(storage="lancedb", llm=MagicMock(), embedder=embedder)

    view = _RecordingView(mem._storage)
    mem._storage = view
    record = mem.remember("Ship on Fridays.", scope="/team", importance=0.5)
    matches = mem.recall("ship", scope="/team", depth="shallow")

    assert mem._storage is view
    assert view.saved == [record]
    assert [m.record.content for m in matches] == ["Ship on Fridays."]
    assert make.specs == ["lancedb"]


def test_storage_location_is_fixed_when_memory_is_constructed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(first / "env"))
    default = Memory()
    relative = Memory(storage="./db")

    monkeypatch.chdir(second)
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(second / "env"))
    _ = default._storage
    _ = relative._storage

    assert (first / "env" / "memory").is_dir()
    assert (first / "db").is_dir()
    assert not (second / "env").exists()
    assert not (second / "db").exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the data folder comes from a Windows API there, not HOME"
)
def test_default_location_uses_the_directory_name_at_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.delenv("CREWAI_STORAGE_DIR", raising=False)
    alpha_dir = Path(user_data_dir("alpha"))
    beta_dir = Path(user_data_dir("beta"))
    assert alpha_dir.is_relative_to(home)
    (tmp_path / "alpha").mkdir()
    (tmp_path / "beta").mkdir()
    monkeypatch.chdir(tmp_path / "alpha")
    mem = Memory()
    monkeypatch.chdir(tmp_path / "beta")

    _ = mem._storage

    assert (alpha_dir / "memory").is_dir()
    assert not beta_dir.exists()


def _unreachable(spec: str) -> _ListStorage:
    raise OSError("storage unreachable")


def test_direct_recall_raises_a_storage_build_failure() -> None:
    factory.set_memory_storage_factory(_unreachable)
    mem = Memory(storage="lancedb", llm=MagicMock(), embedder=_embed)

    with pytest.raises(OSError, match="storage unreachable"):
        mem.recall("launch", depth="shallow")


def test_remember_many_reports_a_storage_build_failure_as_a_save_failure() -> None:
    factory.set_memory_storage_factory(_unreachable)
    mem = Memory(storage="lancedb", llm=MagicMock(), embedder=_embed)
    failures: list[MemorySaveFailedEvent] = []
    failure_seen = threading.Event()

    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(MemorySaveFailedEvent)
        def on_save_failed(_source: Any, event: MemorySaveFailedEvent) -> None:
            failures.append(event)
            failure_seen.set()

        saved = mem.remember_many(
            ["The launch is on Friday."],
            scope="/notes",
            categories=["plan"],
            importance=0.5,
        )
        # The failure event comes from the save future's done-callback, which
        # can run after drain_writes() returns.
        assert failure_seen.wait(timeout=5)

    assert saved == []
    assert [f.error for f in failures] == ["storage unreachable"]


def test_crew_reports_a_storage_build_failure_and_the_task_continues() -> None:
    factory.set_memory_storage_factory(_unreachable)
    agent = Agent(role="Researcher", goal="Research", backstory="You research.")
    task = Task(
        description="Find the launch date", expected_output="A date.", agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], memory=True)
    agent.crew = crew  # as kickoff's setup_agents does
    failures: list[MemoryRetrievalFailedEvent] = []

    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(MemoryRetrievalFailedEvent)
        def on_retrieval_failed(
            _source: Any, event: MemoryRetrievalFailedEvent
        ) -> None:
            failures.append(event)

        prompt = agent._retrieve_memory_context(task, "the prompt")
        crewai_event_bus.flush()

    assert prompt == "the prompt"
    assert [f.error for f in failures] == ["storage unreachable"]


def test_close_on_unused_memory_builds_nothing() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")

    mem.close()

    assert make.specs == []


def test_close_closes_a_backend_built_on_first_use() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    backend = mem._storage

    mem.close()

    assert make.built == [backend]
    assert backend.closed is True


def test_unconfigured_storage_raises_on_first_use() -> None:
    mem = Memory(storage=None)

    with pytest.raises(RuntimeError, match="Memory storage was never configured"):
        _ = mem._storage


def test_remember_recall_round_trip_through_a_lazily_built_backend() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    embedder = MagicMock(side_effect=lambda texts: [[0.1] * 8 for _ in texts])
    mem = Memory(storage="lancedb", llm=MagicMock(), embedder=embedder)

    record = mem.remember(
        "We decided to use Python.",
        scope="/project",
        categories=["decision"],
        importance=0.7,
    )
    matches = mem.recall("Python decision", scope="/project", depth="shallow")

    assert record is not None
    assert [m.record.content for m in matches] == ["We decided to use Python."]
    assert make.specs == ["lancedb"]
    assert make.built[0].records == [record]


def test_deepcopy_after_assigning_storage_builds_no_lazy_backend() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    mem._storage = _ListStorage()

    deep = copy.deepcopy(mem)

    assert make.specs == []
    assert isinstance(deep._storage, _ListStorage)
    deep.close()
    mem.close()
    assert make.specs == []


def test_close_closes_a_built_backend_replaced_by_assignment() -> None:
    make = _CountingFactory()
    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    lazy_backend = mem._storage
    replacement = _ListStorage()
    mem._storage = replacement

    mem.close()

    assert lazy_backend.closed is True
    assert replacement.closed is True


def test_close_does_not_double_close_a_wrapped_built_backend() -> None:
    class CountingStorage(_ListStorage):
        def __init__(self) -> None:
            super().__init__()
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    built: list[CountingStorage] = []

    def make(spec: str) -> CountingStorage:
        backend = CountingStorage()
        built.append(backend)
        return backend

    factory.set_memory_storage_factory(make)
    mem = Memory(storage="lancedb")
    view = _RecordingView(mem._storage)
    mem._storage = view

    mem.close()

    assert built[0].close_calls == 1
