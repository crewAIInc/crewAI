"""Tests for the pluggable memory storage factory seam.

We verify our own logic: the set/get round-trip, that a registered factory is
consulted for string ``storage`` specs (and receives the spec), and that an
explicit ``storage=`` instance bypasses the factory entirely.
"""

from __future__ import annotations

import sys

import pytest

from crewai.flow.flow import Flow
import crewai.memory.storage.factory as factory
from crewai.memory.unified_memory import Memory


@pytest.fixture(autouse=True)
def reset_factory():
    """Reset the factory around each test without clobbering preexisting state."""
    original = factory._factory
    factory.set_memory_storage_factory(None)
    yield
    factory.set_memory_storage_factory(original)


def test_resolve_reflects_registered_factory():
    sentinel = object()
    assert factory.resolve_memory_storage("lancedb") is None

    factory.set_memory_storage_factory(lambda spec: sentinel)
    assert factory.resolve_memory_storage("lancedb") is sentinel

    factory.set_memory_storage_factory(None)
    assert factory.resolve_memory_storage("lancedb") is None


def test_factory_backend_used_for_string_spec():
    sentinel = object()
    factory.set_memory_storage_factory(lambda spec: sentinel)

    mem = Memory(storage="lancedb")

    assert mem._storage is sentinel


def test_factory_receives_the_raw_spec():
    seen: list[str] = []

    def make(spec):
        seen.append(spec)
        return object()

    factory.set_memory_storage_factory(make)
    mem = Memory(storage="some/custom/path")
    _ = mem._storage

    assert seen == ["some/custom/path"]


def test_explicit_storage_instance_bypasses_factory():
    factory_called = False

    def make(spec):
        nonlocal factory_called
        factory_called = True
        return object()

    factory.set_memory_storage_factory(make)

    explicit = object()
    mem = Memory(storage=explicit)  # type: ignore[arg-type]

    assert mem._storage is explicit
    assert factory_called is False


@pytest.fixture
def without_lancedb(monkeypatch):
    monkeypatch.delitem(sys.modules, "crewai.memory.storage.lancedb_storage", raising=False)
    monkeypatch.setitem(sys.modules, "lancedb", None)


@pytest.mark.parametrize("storage", ["lancedb", "custom/path"])
def test_missing_lancedb_names_install_extra(without_lancedb, storage):
    with pytest.raises(ImportError, match=r"crewai\[lancedb\]"):
        Memory(storage=storage)


def test_flow_and_custom_storage_without_lancedb(without_lancedb, caplog):
    class ExampleFlow(Flow):
        pass

    assert ExampleFlow().memory is None
    assert any(
        record.levelname == "WARNING"
        and "Default memory disabled" in record.message
        and "crewai[lancedb]" in record.message
        for record in caplog.records
    )

    caplog.clear()
    backend = object()
    assert Memory(storage=backend)._storage is backend
    factory.set_memory_storage_factory(lambda spec: backend)
    assert ExampleFlow().memory._storage is backend
    assert "Default memory disabled" not in caplog.text


def test_flow_propagates_unrelated_import_errors():
    def broken_factory(spec):
        raise ModuleNotFoundError("missing custom dependency")

    factory.set_memory_storage_factory(broken_factory)
    with pytest.raises(ModuleNotFoundError, match="missing custom dependency"):
        Flow()
