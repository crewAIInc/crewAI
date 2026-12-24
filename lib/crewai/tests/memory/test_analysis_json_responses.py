"""Structured memory analyses also accept JSON strings from custom LLMs."""

import json
from unittest.mock import Mock

import pytest
from crewai.memory.analyze import (
    analyze_for_consolidation,
    analyze_for_save,
    analyze_query,
    extract_memories_from_content,
)
from crewai.memory.types import MemoryRecord


@pytest.mark.parametrize("function_calling", [False, True])
@pytest.mark.parametrize("operation", ["save", "query", "consolidate", "extract"])
def test_analysis_accepts_json_response(operation: str, function_calling: bool) -> None:
    llm = Mock()
    llm.supports_function_calling.return_value = function_calling
    payloads = {
        "save": {
            "suggested_scope": "/notes",
            "categories": ["decisions"],
            "importance": 0.8,
        },
        "query": {
            "keywords": ["database"],
            "suggested_scopes": ["/notes"],
            "complexity": "complex",
            "recall_queries": ["database choice"],
        },
        "consolidate": {
            "actions": [],
            "insert_new": False,
            "insert_reason": "duplicate",
        },
        "extract": {"memories": ["The database is PostgreSQL."]},
    }
    llm.call.return_value = json.dumps(payloads[operation])
    if operation == "save":
        result = analyze_for_save("database choice", [], [], llm)
        assert result.suggested_scope == "/notes"
        assert result.categories == ["decisions"]
    elif operation == "query":
        result = analyze_query("database choice", ["/notes"], None, llm)
        assert result.keywords == ["database"]
        assert result.complexity == "complex"
    elif operation == "consolidate":
        result = analyze_for_consolidation(
            "database choice", [MemoryRecord(content="stored fact")], llm
        )
        assert result.insert_new is False
        assert result.insert_reason == "duplicate"
    else:
        assert (
            extract_memories_from_content("database choice", llm)
            == payloads[operation]["memories"]
        )
    llm.call.assert_called_once()
    assert ("response_model" in llm.call.call_args.kwargs) is function_calling
