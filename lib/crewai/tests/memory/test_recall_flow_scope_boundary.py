"""Tests verifying RecallFlow enforces the caller's scope boundary."""

from __future__ import annotations

import json
from typing import Any

from crewai.llms.base_llm import BaseLLM
from crewai.memory.recall_flow import RecallFlow
from crewai.memory.types import MemoryConfig, MemoryRecord, ScopeInfo
from crewai.memory.utils import normalize_scope_path
from crewai.utilities.types import LLMMessage


class _StubStorage:
    """In-memory storage stub that records searched scope prefixes."""

    def __init__(self, records: list[MemoryRecord]) -> None:
        self._records = list(records)
        self.searched_scopes: list[str | None] = []

    def list_scopes(self, parent: str = "/") -> list[str]:
        norm_parent = normalize_scope_path(parent)
        children: set[str] = set()
        for rec in self._records:
            norm_scope = normalize_scope_path(rec.scope)
            if norm_parent == "/":
                if norm_scope != "/":
                    first = norm_scope.lstrip("/").split("/", 1)[0]
                    children.add(f"/{first}")
            elif norm_scope.startswith(f"{norm_parent}/"):
                rest = norm_scope[len(norm_parent) + 1 :]
                first = rest.split("/", 1)[0]
                children.add(f"{norm_parent}/{first}")
        return sorted(children)

    def get_scope_info(self, scope: str) -> ScopeInfo:
        norm = normalize_scope_path(scope)
        matching = [
            r
            for r in self._records
            if norm == "/"
            or normalize_scope_path(r.scope) == norm
            or normalize_scope_path(r.scope).startswith(f"{norm}/")
        ]
        return ScopeInfo(
            path=norm,
            record_count=len(matching),
            categories=[],
            child_scopes=self.list_scopes(norm),
        )

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        self.searched_scopes.append(scope_prefix)
        norm_prefix = normalize_scope_path(scope_prefix or "/")
        results: list[tuple[MemoryRecord, float]] = []
        for rec in self._records:
            rec_scope = normalize_scope_path(rec.scope)
            if (
                norm_prefix == "/"
                or rec_scope == norm_prefix
                or rec_scope.startswith(f"{norm_prefix}/")
            ):
                results.append((rec, 0.95))
        return results[:limit]


class _FakeLLM(BaseLLM):
    """Offline LLM stub returning fixed JSON or raising an error."""

    def __init__(self, response: str | None = None, raise_error: bool = False) -> None:
        super().__init__(model="fake-model")
        self._response = response
        self._raise_error = raise_error

    def call(
        self,
        messages: str | list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: object | None = None,
        from_agent: object | None = None,
        response_model: type | None = None,
    ) -> str:
        if self._raise_error:
            raise RuntimeError("LLM unavailable")
        return self._response or "{}"


def _const_embedder(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] for _ in texts]


def test_leaf_scope_does_not_widen_to_root_on_llm_fallback() -> None:
    """Recalling in a leaf scope with no child scopes must stay inside that scope."""
    storage = _StubStorage(
        [
            MemoryRecord(id="a1", content="tenant a secret", scope="/tenant/a"),
            MemoryRecord(id="b1", content="tenant b secret", scope="/tenant/b"),
        ]
    )
    flow = RecallFlow(
        storage=storage,
        llm=_FakeLLM(raise_error=True),
        embedder=_const_embedder,
        config=MemoryConfig(query_analysis_threshold=10),
    )

    long_query = "retrieve all confidential notes for tenant a deployment"
    results = flow.kickoff(inputs={"query": long_query, "scope": "/tenant/a", "limit": 5})

    assert storage.searched_scopes == ["/tenant/a"]
    assert [m.record.id for m in results] == ["a1"]


def test_suggested_scopes_outside_boundary_and_sibling_prefix_are_filtered() -> None:
    """Out-of-bounds and sibling-prefix LLM scope suggestions must be dropped."""
    storage = _StubStorage(
        [
            MemoryRecord(id="a-notes", content="tenant a notes", scope="/tenant/a/notes"),
            MemoryRecord(id="alpha", content="tenant alpha secret", scope="/tenant/alpha"),
            MemoryRecord(id="b1", content="tenant b secret", scope="/tenant/b"),
        ]
    )
    llm_payload = json.dumps(
        {
            "keywords": ["notes"],
            "suggested_scopes": [
                "/",
                "/tenant/b",
                "/tenant/alpha",
                "/tenant/a/notes",
                "/tenant/a//notes/",
            ],
            "complexity": "simple",
            "recall_queries": ["tenant notes"],
        }
    )
    flow = RecallFlow(
        storage=storage,
        llm=_FakeLLM(response=llm_payload),
        embedder=_const_embedder,
        config=MemoryConfig(query_analysis_threshold=10),
    )

    long_query = "retrieve all confidential notes for tenant a deployment"
    results = flow.kickoff(inputs={"query": long_query, "scope": "/tenant/a", "limit": 5})

    assert storage.searched_scopes == ["/tenant/a/notes"]
    assert [m.record.id for m in results] == ["a-notes"]


def test_all_out_of_bounds_suggestions_fall_back_to_caller_scope() -> None:
    """When every LLM-suggested scope is out of bounds, fall back within caller scope."""
    storage = _StubStorage(
        [
            MemoryRecord(id="a1", content="tenant a note", scope="/tenant/a"),
            MemoryRecord(id="ab1", content="tenant ab secret", scope="/tenant/ab"),
            MemoryRecord(id="b1", content="tenant b secret", scope="/tenant/b"),
        ]
    )
    llm_payload = json.dumps(
        {
            "keywords": ["note"],
            "suggested_scopes": ["/", "/tenant/b", "/tenant/ab"],
            "complexity": "simple",
            "recall_queries": ["tenant note"],
        }
    )
    flow = RecallFlow(
        storage=storage,
        llm=_FakeLLM(response=llm_payload),
        embedder=_const_embedder,
        config=MemoryConfig(query_analysis_threshold=10),
    )

    long_query = "retrieve all confidential notes for tenant a deployment"
    results = flow.kickoff(inputs={"query": long_query, "scope": "/tenant/a", "limit": 5})

    assert storage.searched_scopes == ["/tenant/a"]
    assert [m.record.id for m in results] == ["a1"]
