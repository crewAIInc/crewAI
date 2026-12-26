"""What `import crewai` loads: not numpy, but always the login libraries."""

from __future__ import annotations

from collections.abc import Callable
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

    import crewai

    print(sorted({"cryptography.fernet", "jwt", "numpy"} & set(sys.modules)))
    """
)


def test_import_crewai_loads_the_login_libraries_and_not_numpy(tmp_path: Path) -> None:
    """The login libraries must load before a run puts the project folder on
    sys.path: loaded later, a project's own `cryptography` or `jwt` would be
    imported instead and handed the saved login."""
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "LOCALAPPDATA": str(tmp_path),
        "CREWAI_DISABLE_TELEMETRY": "true",
    }
    # Set by conftest, and it skips the tracing setup a first run gets.
    env.pop("CREWAI_TESTING", None)

    # A subprocess, so no import from another test can leak in.
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_CREWAI],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['cryptography.fernet', 'jwt']"


_FIND_THEN_EMBED = textwrap.dedent(
    """
    import sys

    from crewai.utilities import project_utils
    from crewai.rag.core.base_embeddings_callable import normalize_embeddings

    getattr(project_utils, sys.argv[1])()
    print(normalize_embeddings([[1.0, 2.0]])[0].tolist(), sys.argv[2] in sys.path)
    """
)


@pytest.mark.parametrize("find", ["get_crews", "get_flows"])
def test_a_project_folder_named_numpy_is_not_imported(
    find: str, tmp_path: Path
) -> None:
    """Looking for a project's crews puts its folder on sys.path, even when it has
    none, so numpy must already be loaded by then."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "numpy.py").write_text("raise SystemExit('the project ran')")
    # A script outside the project, as `-c` would put the project on sys.path itself.
    script = tmp_path / "script.py"
    script.write_text(_FIND_THEN_EMBED)

    result = subprocess.run(
        [sys.executable, str(script), find, str(project.resolve())],
        cwd=project,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "LOCALAPPDATA": str(tmp_path),
            "CREWAI_DISABLE_TELEMETRY": "true",
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[1.0, 2.0] True"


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


def test_star_import_and_dir_still_list_the_lazy_rag_types() -> None:
    star_imported: dict[str, object] = {}
    exec("from crewai.rag.core.types import *", star_imported)

    assert _RAG_TYPES <= star_imported.keys()
    assert _RAG_TYPES <= set(dir(rag_types))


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
