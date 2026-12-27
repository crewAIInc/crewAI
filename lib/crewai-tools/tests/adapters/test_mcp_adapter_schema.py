from crewai_tools.adapters.mcp_adapter import CrewAIToolAdapter
from mcp.types import CallToolResult, Tool
from pydantic import ValidationError
import pytest


def test_adapted_tool_resolves_refs_in_the_input_schema() -> None:
    mcp_tool = Tool(
        name="send_parcel",
        description="Send a parcel",
        inputSchema={
            "type": "object",
            "properties": {
                "sender": {"$ref": "#/$defs/Address"},
                "recipient": {"$ref": "#/$defs/Address"},
            },
            "required": ["sender", "recipient"],
            "$defs": {
                "Address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                }
            },
        },
    )

    tool = CrewAIToolAdapter().adapt(lambda _: CallToolResult(content=[]), mcp_tool)

    args = tool.args_schema.model_validate(
        {"sender": {"city": "Recife"}, "recipient": {"city": "Natal"}}
    )
    assert (args.sender.city, args.recipient.city) == ("Recife", "Natal")
    with pytest.raises(ValidationError, match=r"recipient\.city\n  Field required"):
        tool.args_schema.model_validate({"sender": {"city": "Recife"}, "recipient": {}})
