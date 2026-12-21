"""Factory functions for creating LanceDB clients."""

import os

from crewai_core.lock_store import lock
import lancedb

from crewai.rag.lancedb.client import LanceDBClient
from crewai.rag.lancedb.config import LanceDBConfig


def create_client(config: LanceDBConfig) -> LanceDBClient:
    """Create a LanceDBClient from configuration.

    Args:
        config: LanceDB configuration object.

    Returns:
        Configured LanceDBClient instance.
    """
    lock_name = f"lancedb:{os.path.realpath(config.uri)}"
    if "://" not in config.uri:
        os.makedirs(config.uri, exist_ok=True)

    with lock(lock_name):
        connection = lancedb.connect(config.uri)

    return LanceDBClient(
        client=connection,
        embedding_function=config.embedding_function,
        default_limit=config.limit,
        default_score_threshold=config.score_threshold,
        default_batch_size=config.batch_size,
        lock_name=lock_name,
    )
