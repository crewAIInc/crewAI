import json
from unittest.mock import Mock, patch

from crewai_tools.adapters.enterprise_adapter import EnterpriseActionTool
import pytest


def make_tool(schema):
    return EnterpriseActionTool(
        name="union_action",
        description="Execute a union-valued action",
        enterprise_action_token="test-token",
        action_name="union_action",
        action_schema={
            "function": {
                "parameters": {
                    "type": "object",
                    "properties": {"value": schema},
                    "required": ["value"],
                }
            }
        },
    )


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("value", ["text", 42])
def test_union_accepts_each_primitive_branch(keyword, value):
    tool = make_tool({keyword: [{"type": "string"}, {"type": "integer"}]})
    response = Mock(ok=True)
    response.json.return_value = {"ok": True}

    with patch("requests.post", return_value=response) as post:
        assert json.loads(tool.run(value=value)) == {"ok": True}

    assert post.call_args.kwargs["json"] == {"value": value}
    assert type(post.call_args.kwargs["json"]["value"]) is type(value)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_required_null_branch_is_forwarded(keyword):
    tool = make_tool(
        {keyword: [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}
    )
    response = Mock(ok=True)
    response.json.return_value = {"ok": True}

    with patch("requests.post", return_value=response) as post:
        tool.run(value=None)

    assert post.call_args.kwargs["json"] == {"value": None}


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
def test_object_branches_keep_distinct_nested_models(keyword):
    tool = make_tool(
        {
            keyword: [
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                },
            ]
        }
    )

    parsed = tool.args_schema.model_validate({"value": {"count": 42}})

    assert parsed.model_dump() == {"value": {"count": 42}}
