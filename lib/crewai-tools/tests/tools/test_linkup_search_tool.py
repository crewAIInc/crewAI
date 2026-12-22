from types import SimpleNamespace
from typing import Any

from crewai_tools.tools.linkup.linkup_search_tool import LinkupSearchTool


class FakeLinkupClient:
    def __init__(self, response: Any) -> None:
        self.response = response

    def search(self, query: str, depth: str, output_type: str) -> Any:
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


class RecordingLinkupClient:
    """Fake client that records calls and enforces the SDK's structured contract."""

    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        *,
        depth: str,
        output_type: str,
        structured_output_schema: dict[str, Any] | str | None = None,
    ) -> Any:
        self.calls.append(
            {
                "query": query,
                "depth": depth,
                "output_type": output_type,
                "structured_output_schema": structured_output_schema,
            }
        )
        if output_type == "structured" and structured_output_schema is None:
            raise TypeError(
                "structured_output_schema must be provided when output_type is "
                "'structured'"
            )
        return self.response


def test_structured_output_forwards_the_schema_and_returns_the_object() -> None:
    tool = LinkupSearchTool(api_key="test-key")
    client = RecordingLinkupClient({"sentiment": "positive"})
    tool._client = client
    schema = {"type": "object", "properties": {"sentiment": {"type": "string"}}}

    result = tool._run(
        query="question",
        output_type="structured",
        structured_output_schema=schema,
    )

    assert client.calls == [
        {
            "query": "question",
            "depth": "standard",
            "output_type": "structured",
            "structured_output_schema": schema,
        }
    ]
    assert result == {"success": True, "results": {"sentiment": "positive"}}


def test_structured_output_without_a_schema_reports_the_sdk_error() -> None:
    tool = LinkupSearchTool(api_key="test-key")
    tool._client = RecordingLinkupClient({"sentiment": "positive"})

    result = tool._run(query="question", output_type="structured")

    assert result["success"] is False
    assert "structured_output_schema" in result["error"]
