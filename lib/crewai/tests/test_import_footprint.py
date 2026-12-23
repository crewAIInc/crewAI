"""`import crewai` leaves numpy, cryptography and jwt for their first use."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any, get_type_hints

import numpy as np
from pydantic import ValidationError
import pytest

from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.a2a.auth import AuthenticatedUser, ServerAuthScheme
import crewai.rag.core.types as rag_types
from crewai.rag.core.base_embeddings_callable import (
    EmbeddingFunction,
    normalize_embeddings,
    validate_embeddings,
)
from crewai.rag.embeddings.providers.custom.embedding_callable import (
    CustomEmbeddingFunction,
)


_IMPORT_CREWAI = textwrap.dedent(
    """
    import sys

    # Installed by an extra, and it imports cryptography and jwt itself.
    sys.modules["redis"] = None

    from crewai_core.token_manager import TokenManager

    if sys.argv[1] == "create-key":
        TokenManager()
        sys.exit()

    import crewai

    print(sorted({"cryptography", "jwt", "numpy"} & set(sys.modules)))
    """
)


def _run(step: str, home: Path) -> str:
    env = {
        **os.environ,
        "HOME": str(home),
        "LOCALAPPDATA": str(home),
        "CREWAI_DISABLE_TELEMETRY": "true",
    }
    # Set by conftest, and it skips the tracing setup a first run gets.
    env.pop("CREWAI_TESTING", None)
    # A subprocess, so no import from another test can leak in.
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CREWAI, step],
        cwd=home,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_import_crewai_loads_no_array_or_login_library(tmp_path: Path) -> None:
    # The first import on a machine creates the token key, which needs cryptography.
    _run("create-key", tmp_path)

    assert _run("import", tmp_path) == "[]"


_RAG_TYPES = {
    "DType32",
    "DType64",
    "DTypeCommon",
    "Documents",
    "Embeddable",
    "Embedding",
    "Embeddings",
    "FloatingType",
    "Images",
    "IntegerType",
    "NumberType",
    "PyEmbedding",
    "PyEmbeddings",
    "ScalarType",
    "T",
}


@pytest.mark.parametrize("name", sorted(_RAG_TYPES))
def test_rag_types_still_offers_every_name(name: str) -> None:
    assert getattr(rag_types, name) is not None


@pytest.mark.parametrize(
    ("module", "names"),
    [
        ("crewai.rag.core.types", _RAG_TYPES),
        (
            "crewai.a2a.auth",
            {"EnterpriseTokenAuth", "OIDCAuth", "SimpleTokenAuth"},
        ),
    ],
)
def test_star_import_and_dir_still_list_the_lazy_names(
    module: str, names: set[str]
) -> None:
    star_imported: dict[str, object] = {}
    exec(f"from {module} import *", star_imported)

    assert names <= star_imported.keys()
    assert names <= set(dir(importlib.import_module(module)))


def test_rag_types_rejects_an_unknown_name() -> None:
    with pytest.raises(
        AttributeError,
        match="module 'crewai.rag.core.types' has no attribute 'Missing'",
    ):
        rag_types.Missing  # noqa: B018


@pytest.mark.parametrize(
    ("function", "returns"),
    [
        (normalize_embeddings, rag_types.Embeddings | None),
        (validate_embeddings, rag_types.Embeddings),
        (EmbeddingFunction.embed_query, rag_types.Embeddings),
        (ServerAuthScheme.authenticate, AuthenticatedUser),
        (CustomEmbeddingFunction.embed_query, rag_types.Embeddings),
    ],
)
def test_type_hints_still_resolve(
    function: Callable[..., Any], returns: object
) -> None:
    assert get_type_hints(function)["return"] == returns


def test_chunk_embeddings_accept_arrays() -> None:
    vector = np.array([0.1, 0.2], dtype=np.float32)

    source = StringKnowledgeSource(content="text", chunk_embeddings=[vector])

    assert source.get_embeddings()[0] is vector


def test_chunk_embeddings_reject_anything_but_arrays() -> None:
    with pytest.raises(
        ValidationError, match="Input should be an instance of ndarray"
    ):
        StringKnowledgeSource(content="text", chunk_embeddings=[[0.1, 0.2]])
