import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from crewai_tools.tools.linkup.linkup_search_tool import LinkupSearchTool


@pytest.fixture(autouse=True)
def fake_linkup_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool imports LinkupClient in __init__; fake it so tests do not
    require linkup-sdk (or hit its interactive install prompt)."""
    linkup = ModuleType("linkup")
    linkup.LinkupClient = lambda api_key=None: SimpleNamespace()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "linkup", linkup)


class FakeLinkupClient:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        depth: str,
        output_type: str,
        structured_output_schema: str | None = None,
    ) -> Any:
        self.calls.append(
            {
                "query": query,
                "depth": depth,
                "output_type": output_type,
                "structured_output_schema": structured_output_schema,
            }
        )
        return self.response


def make_tool(response: Any) -> LinkupSearchTool:
    tool = LinkupSearchTool(api_key="test-key")
    tool._client = FakeLinkupClient(response)
    return tool


def test_search_results_output_is_unchanged() -> None:
    tool = make_tool(
        SimpleNamespace(
            results=[
                SimpleNamespace(name="Example", url="https://example.com", content="c")
            ]
        )
    )

    assert tool._run(query="question") == {
        "success": True,
        "results": [
            {"name": "Example", "url": "https://example.com", "content": "c"}
        ],
    }


def test_sourced_answer_output_returns_answer_and_sources() -> None:
    tool = make_tool(
        SimpleNamespace(
            answer="The answer",
            sources=[
                SimpleNamespace(
                    name="Example", url="https://example.com", snippet="snippet"
                )
            ],
        )
    )

    assert tool._run(query="question", output_type="sourcedAnswer") == {
        "success": True,
        "answer": "The answer",
        "sources": [
            {"name": "Example", "url": "https://example.com", "snippet": "snippet"}
        ],
    }


def test_structured_output_passes_schema_and_returns_data() -> None:
    tool = make_tool(SimpleNamespace(data={"events": ["a", "b"]}))
    schema = '{"type": "object", "properties": {"events": {"type": "array"}}}'

    result = tool._run(
        query="question",
        output_type="structured",
        structured_output_schema=schema,
    )

    assert result == {"success": True, "data": {"events": ["a", "b"]}}
    assert tool._client.calls[0]["structured_output_schema"] == schema


def test_structured_output_without_schema_fails_without_calling_api() -> None:
    tool = make_tool(SimpleNamespace(data={"events": []}))

    result = tool._run(query="question", output_type="structured")

    assert result["success"] is False
    assert "structured_output_schema" in result["error"]
    assert tool._client.calls == []
