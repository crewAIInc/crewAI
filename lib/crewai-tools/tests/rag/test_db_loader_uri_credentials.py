"""Percent-encoded credentials in db_uri must reach the driver decoded.

A password containing ``@`` or ``:`` can only appear in a URI in
percent-encoded form; ``urlparse`` does not decode it, so the loaders
used to attempt authentication with the literal ``p%40ss%3Aword``.
"""

import importlib
import sys
import types

from crewai_tools.rag.source_content import SourceContent
import pytest


class _FakeCursor:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query):
        pass

    def fetchall(self):
        return [{"id": 1}]


class _FakeConnection:
    def cursor(self):
        return _FakeCursor()

    def close(self):
        pass


def _install_fake_driver(monkeypatch, name, submodule, cursor_attr, captured):
    module = types.ModuleType(name)
    module.Error = type("Error", (Exception,), {})

    def connect(**kwargs):
        captured.update(kwargs)
        return _FakeConnection()

    module.connect = connect
    sub = types.ModuleType(f"{name}.{submodule}")
    setattr(sub, cursor_attr, object)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, f"{name}.{submodule}", sub)


@pytest.mark.parametrize(
    ("driver", "submodule", "cursor_attr", "loader_module", "loader_name", "uri"),
    [
        (
            "psycopg2",
            "extras",
            "RealDictCursor",
            "crewai_tools.rag.loaders.postgres_loader",
            "PostgresLoader",
            "postgresql://user%40corp:p%40ss%3Aword@db.example.com:5432/my%20db",
        ),
        (
            "pymysql",
            "cursors",
            "DictCursor",
            "crewai_tools.rag.loaders.mysql_loader",
            "MySQLLoader",
            "mysql://user%40corp:p%40ss%3Aword@db.example.com:3306/my%20db",
        ),
    ],
)
def test_percent_encoded_credentials_are_decoded(
    monkeypatch, driver, submodule, cursor_attr, loader_module, loader_name, uri
):
    captured = {}
    had_driver = driver in sys.modules
    _install_fake_driver(monkeypatch, driver, submodule, cursor_attr, captured)
    try:
        # The loader modules import the driver at module level; reload so
        # they bind to the fake even if a real driver was imported earlier.
        module = importlib.reload(importlib.import_module(loader_module))
        loader = getattr(module, loader_name)()

        result = loader.load(SourceContent("SELECT 1"), metadata={"db_uri": uri})
    finally:
        # Undo the fake binding so later tests see the real driver again:
        # restore the original modules and reload, or drop the loader
        # module entirely when no real driver is installed.
        monkeypatch.undo()
        if had_driver:
            importlib.reload(importlib.import_module(loader_module))
        else:
            sys.modules.pop(loader_module, None)

    assert captured["user"] == "user@corp"
    assert captured["password"] == "p@ss:word"
    assert captured["database"] == "my db"
    assert result.metadata["database"] == "my db"


def test_postgres_uri_query_params_reach_the_driver(monkeypatch):
    """?sslmode=require must not be silently dropped from the db_uri."""
    captured = {}
    had_driver = "psycopg2" in sys.modules
    _install_fake_driver(monkeypatch, "psycopg2", "extras", "RealDictCursor", captured)
    try:
        module = importlib.reload(
            importlib.import_module("crewai_tools.rag.loaders.postgres_loader")
        )
        module.PostgresLoader().load(
            SourceContent("SELECT 1"),
            metadata={
                "db_uri": "postgresql://user:pass@db.example.com:5432/app"
                "?sslmode=require&connect_timeout=5"
            },
        )
    finally:
        monkeypatch.undo()
        if had_driver:
            importlib.reload(
                importlib.import_module("crewai_tools.rag.loaders.postgres_loader")
            )
        else:
            sys.modules.pop("crewai_tools.rag.loaders.postgres_loader", None)

    assert captured["sslmode"] == "require"
    assert captured["connect_timeout"] == "5"
    assert captured["database"] == "app"
