"""LanceDB provider: config defaults, factory wiring and client contract."""

from __future__ import annotations

import os

import pytest

from crewai.rag.config.base import BaseRagConfig
from crewai.rag.core.base_client import BaseClient
from crewai.rag.factory import create_client
from crewai.rag.lancedb.client import LanceDBClient
from crewai.rag.lancedb.config import LanceDBConfig


def _embedder(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] for _ in texts]


@pytest.fixture(autouse=True)
def _storage_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))


def test_config_defaults_follow_storage_dir(tmp_path):
    config = LanceDBConfig(embedding_function=_embedder)

    assert config.provider == "lancedb"
    assert isinstance(config, BaseRagConfig)
    assert config.uri.startswith(str(tmp_path))
    assert os.path.basename(config.uri) == "lancedb_knowledge"
    assert (config.limit, config.score_threshold, config.batch_size) == (5, 0.6, 100)


def test_config_uri_does_not_collide_with_memory_store(tmp_path):
    config = LanceDBConfig(embedding_function=_embedder)

    assert os.path.basename(config.uri) != "memory"


def test_create_client_builds_lancedb_client(tmp_path):
    uri = str(tmp_path / "db")
    config = LanceDBConfig(
        uri=uri,
        embedding_function=_embedder,
        limit=7,
        score_threshold=0.3,
        batch_size=10,
    )

    client = create_client(config)

    assert isinstance(client, LanceDBClient)
    assert os.path.isdir(uri)
    assert client.embedding_function is _embedder
    assert (
        client.default_limit,
        client.default_score_threshold,
        client.default_batch_size,
    ) == (7, 0.3, 10)
    assert client.client.list_tables().tables == []


def test_client_satisfies_base_client_protocol(tmp_path):
    client = create_client(
        LanceDBConfig(uri=str(tmp_path / "db"), embedding_function=_embedder)
    )

    assert isinstance(client, BaseClient)
