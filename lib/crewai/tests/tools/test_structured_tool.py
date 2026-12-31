from copy import deepcopy
import json
from typing import Any

from crewai.tools import BaseTool
from crewai.tools.mcp_native_tool import MCPNativeTool
from crewai.tools.mcp_tool_wrapper import MCPToolWrapper
from crewai.tools.structured_tool import CrewStructuredTool
from crewai.utilities.agent_utils import convert_tools_to_openai_schema
from crewai.utilities.pydantic_schema_utils import (
    create_model_from_schema,
    generate_model_description,
    strip_null_from_types,
)
from jsonschema import Draft202012Validator
from pydantic import (
    AliasChoices,
    AliasGenerator,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
)
import pytest


class TestPromptNullability:
    @staticmethod
    def prompt_schema(
        tool: BaseTool | CrewStructuredTool,
        valid_args: dict[str, Any],
        remote_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arguments = tool.formatted_description.split("Tool Arguments: ", 1)[1]
        prompt: dict[str, Any] = json.loads(
            arguments.rsplit("\nTool Description:", 1)[0]
        )
        structured = tool.to_structured_tool() if isinstance(tool, BaseTool) else tool
        # The default renderer is main's prompt path. Only null branches may differ.
        main_prompt = generate_model_description(tool.args_schema)["json_schema"][
            "schema"
        ]
        assert strip_null_from_types(deepcopy(prompt)) == main_prompt
        structured._parse_args(valid_args)
        remote = Draft202012Validator(remote_schema) if remote_schema else None
        if remote:
            remote.validate(valid_args)

        def check(schema: dict[str, Any], value: Any, path: list[str | int]) -> None:
            if path:
                probe = deepcopy(valid_args)
                parent: Any = probe
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = None
                if Draft202012Validator(schema).is_valid(None):
                    structured._parse_args(probe)
                elif remote:
                    assert not remote.is_valid(probe), path
            for name, prop in schema.get("properties", {}).items():
                check(prop, value[name], [*path, name])
            if "items" in schema:
                for index, item in enumerate(value):
                    check(schema["items"], item, [*path, index])

        check(prompt, valid_args, [])
        return prompt

    def test_python_optional_matches_native(self) -> None:
        class LookupArgs(BaseModel):
            query: str
            country: str | None = None

        class LookupTool(BaseTool):
            name: str = "lookup"
            description: str = "Look up a query."
            args_schema: type[BaseModel] = LookupArgs

            def _run(self, query: str, country: str | None = None) -> str:
                return query

        tool = LookupTool()
        expected = {
            "query": {"title": "Query", "type": "string"},
            "country": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Country",
            },
        }
        native, _, _ = convert_tools_to_openai_schema([tool])
        assert native[0]["function"]["parameters"]["properties"] == expected
        structured = tool.to_structured_tool()
        restored = CrewStructuredTool.model_validate_json(structured.model_dump_json())
        for candidate in (tool, structured, restored):
            prompt = self.prompt_schema(candidate, {"query": "test", "country": "US"})
            assert prompt["properties"] == expected
            assert prompt["required"] == ["query", "country"]

    @pytest.mark.parametrize("wrapper", [MCPNativeTool, MCPToolWrapper])
    @pytest.mark.parametrize(
        ("field_schema", "nullable", "native_nullable", "required"),
        [
            pytest.param({"type": "integer"}, False, True, False, id="omittable"),
            pytest.param(
                {"type": "integer", "default": 10}, False, False, False, id="default"
            ),
            pytest.param(
                {"type": "integer", "default": None},
                False,
                True,
                False,
                id="null-default",
            ),
            pytest.param(
                {"type": ["integer", "null"]}, True, True, False, id="nullable-type"
            ),
            pytest.param(
                {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                True,
                True,
                True,
                id="nullable-anyof-required",
            ),
            pytest.param(
                {"type": "integer", "nullable": True, "default": 10},
                False,
                False,
                False,
                id="nullable-keyword-default",
            ),
            pytest.param(
                {"type": "integer", "nullable": True},
                False,
                False,
                True,
                id="nullable-keyword-required",
            ),
            pytest.param({"type": "integer"}, False, False, True, id="required"),
            *[
                pytest.param(
                    {"anyOf": [{"type": "integer"}, null_schema]},
                    True,
                    True,
                    required,
                    id=f"nullable-{kind}-{'required' if required else 'omittable'}",
                )
                for kind, null_schema in (
                    ("const", {"const": None}),
                    ("enum", {"enum": [None]}),
                )
                for required in (True, False)
            ],
        ],
    )
    def test_remote_field_uses_original_nullability(
        self,
        wrapper: type[MCPNativeTool] | type[MCPToolWrapper],
        field_schema: dict[str, Any],
        nullable: bool,
        native_nullable: bool,
        required: bool,
    ) -> None:
        remote_schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": field_schema},
            "required": ["query", "limit"] if required else ["query"],
        }
        model = create_model_from_schema(remote_schema)
        kwargs = (
            {"client_factory": lambda: None}
            if wrapper is MCPNativeTool
            else {"mcp_server_params": {"url": "https://example.test/mcp"}}
        )
        tool = wrapper(
            tool_name="lookup",
            tool_schema={"args_schema": model, "description": "Look up a query."},
            server_name="remote",
            **kwargs,
        )
        native_property = model.model_json_schema()["properties"]["limit"]
        assert Draft202012Validator(native_property).is_valid(None) is native_nullable

        structured = tool.to_structured_tool()
        restored = CrewStructuredTool.model_validate_json(structured.model_dump_json())
        for candidate in (tool, structured, restored):
            for _ in range(2):
                native, _, _ = convert_tools_to_openai_schema([tool])
                assert (
                    native[0]["function"]["parameters"]["properties"]["limit"]
                    == native_property
                )
                prompt = self.prompt_schema(
                    candidate, {"query": "test", "limit": 7}, remote_schema
                )
                limit = prompt["properties"]["limit"]
                assert Draft202012Validator(limit).is_valid(None) is nullable
                if nullable:
                    assert {"type": "integer"} in limit["anyOf"]
                else:
                    assert "anyOf" not in limit
                    assert limit["type"] == "integer"
                assert prompt["properties"]["query"] == {
                    "title": "Query",
                    "type": "string",
                }
                assert prompt["required"] == ["query", "limit"]
                assert (
                    candidate.args_schema.model_json_schema()["properties"]["limit"]
                    == native_property
                )
        assert model.model_json_schema()["properties"]["limit"] == native_property

    def test_nested_remote_fields_keep_distinct_nullability(self) -> None:
        remote_schema = {
            "type": "object",
            "properties": {
                "filters": {"type": "array", "items": {"$ref": "#/$defs/Filter"}}
            },
            "$defs": {
                "Filter": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer"},
                        "country": {"type": ["string", "null"]},
                    },
                }
            },
        }
        model = create_model_from_schema(remote_schema)
        tool = MCPNativeTool(
            client_factory=lambda: None,
            tool_name="lookup",
            tool_schema={"args_schema": model, "description": "Look up a query."},
            server_name="remote",
        )
        native_before, _, _ = convert_tools_to_openai_schema([tool])
        restored = CrewStructuredTool.model_validate_json(
            tool.to_structured_tool().model_dump_json()
        )
        for candidate in (tool, restored):
            prompt = self.prompt_schema(
                candidate, {"filters": [{"limit": 7, "country": "US"}]}, remote_schema
            )
            filters = prompt["properties"]["filters"]
            assert "anyOf" not in filters
            properties = filters["items"]["properties"]
            assert properties["limit"]["type"] == "integer"
            assert "anyOf" not in properties["limit"]
            assert {"type": "null"} in properties["country"]["anyOf"]
        native_after, _, _ = convert_tools_to_openai_schema([tool])
        assert native_after == native_before

    @pytest.mark.parametrize("wrapper", [MCPNativeTool, MCPToolWrapper])
    def test_omittable_remote_object_preserves_metadata(
        self, wrapper: type[MCPNativeTool] | type[MCPToolWrapper]
    ) -> None:
        remote_schema = {
            "type": "object",
            "properties": {
                "filters": {
                    "type": "object",
                    "description": "Filter results by country and limit.",
                    "default": None,
                    "properties": {
                        "country": {"type": "string", "description": "Country code."},
                        "limit": {"type": "integer", "default": 10},
                    },
                    "required": ["country"],
                }
            },
        }
        model = create_model_from_schema(remote_schema)
        kwargs = (
            {"client_factory": lambda: None}
            if wrapper is MCPNativeTool
            else {"mcp_server_params": {"url": "https://example.test/mcp"}}
        )
        tool = wrapper(
            tool_name="lookup",
            tool_schema={"args_schema": model, "description": "Look up a query."},
            server_name="remote",
            **kwargs,
        )
        structured = tool.to_structured_tool()
        restored = CrewStructuredTool.model_validate_json(structured.model_dump_json())
        for candidate in (tool, structured, restored):
            prompt = self.prompt_schema(
                candidate, {"filters": {"country": "US", "limit": 7}}, remote_schema
            )
            filters = prompt["properties"]["filters"]
            assert (
                filters["description"]
                == remote_schema["properties"]["filters"]["description"]
            )
            assert filters["default"] is None
            assert not Draft202012Validator(filters).is_valid(None)

    @pytest.mark.parametrize(
        "alias_generator",
        [
            str.upper,
            AliasGenerator(validation_alias=str.upper),
            AliasGenerator(
                validation_alias=lambda name: AliasChoices(
                    AliasPath("params", name), name.upper()
                ),
                serialization_alias=str.title,
            ),
            AliasGenerator(validation_alias=lambda name: AliasPath("params", name)),
        ],
        ids=["alias", "validation-alias", "alias-choices", "alias-path"],
    )
    def test_remote_aliases_preserve_nullability(self, alias_generator: Any) -> None:
        model = create_model_from_schema(
            {"type": "object", "properties": {"limit": {"type": "integer"}}},
            __config__=ConfigDict(
                alias_generator=alias_generator, validate_by_name=True
            ),
        )
        tool = CrewStructuredTool(
            name="lookup", description="Look up a query.", args_schema=model
        )
        native = model.model_json_schema()
        property_name = next(iter(native["properties"]))
        checkpoint = tool.model_dump_json()
        restored = CrewStructuredTool.model_validate_json(checkpoint)
        for candidate in (tool, restored):
            prompt = self.prompt_schema(candidate, {property_name: 7})
            assert prompt["properties"][property_name]["type"] == "integer"
            assert "anyOf" not in prompt["properties"][property_name]
        assert (
            json.loads(checkpoint)["args_schema"]["properties"][property_name][
                "x-crewai-original-nullable"
            ]
            is False
        )
        assert model.model_json_schema() == native

    def test_old_checkpoint_cannot_recover_original_remote_nullability(self) -> None:
        """Legacy synthetic Optional is indistinguishable from genuine nullability."""
        restored = CrewStructuredTool.model_validate_json(
            json.dumps(
                {
                    "name": "lookup",
                    "description": "Look up a query.",
                    "args_schema": {
                        "type": "object",
                        "properties": {
                            "limit": {
                                "anyOf": [{"type": "integer"}, {"type": "null"}],
                                "default": None,
                            }
                        },
                    },
                }
            )
        )
        prompt = self.prompt_schema(restored, {"limit": 7})
        assert prompt["properties"]["limit"]["anyOf"] == [
            {"type": "integer"},
            {"type": "null"},
        ]
        assert restored._parse_args({"limit": None}) == {"limit": None}

    def test_remote_array_nullability_is_distinct_from_item_nullability(self) -> None:
        remote_schema = {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": ["integer", "null"]}},
                "anything": {},
            },
            "required": ["values", "anything"],
        }
        model = create_model_from_schema(remote_schema)
        tool = CrewStructuredTool(
            name="lookup", description="Look up values.", args_schema=model
        )
        properties = self.prompt_schema(
            tool, {"values": [7], "anything": "test"}, remote_schema
        )["properties"]
        assert properties["anything"] == {"title": "Anything"}
        values = properties["values"]
        assert "anyOf" not in values
        assert values["type"] == "array"
        assert values["items"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]


@pytest.fixture
def basic_function():
    def test_func(param1: str, param2: int = 0) -> str:
        """Test function with basic params."""
        return f"{param1} {param2}"

    return test_func


@pytest.fixture
def schema_class():
    class TestSchema(BaseModel):
        param1: str
        param2: int = Field(default=0)

    return TestSchema


def test_initialization(basic_function, schema_class):
    """Test basic initialization of CrewStructuredTool"""
    tool = CrewStructuredTool(
        name="test_tool",
        description="Test tool description",
        func=basic_function,
        args_schema=schema_class,
    )

    assert tool.name == "test_tool"
    assert tool.description == "Test tool description"
    assert tool.func == basic_function
    assert tool.args_schema == schema_class


def test_cache_function_passed_through(basic_function, schema_class):
    """Test that cache_function is stored on CrewStructuredTool."""

    def no_cache(_args: dict, _result: str) -> bool:
        return False

    tool = CrewStructuredTool(
        name="test_tool",
        description="Test tool description",
        func=basic_function,
        args_schema=schema_class,
        cache_function=no_cache,
    )

    assert tool.cache_function is no_cache


def test_base_tool_passes_cache_function_to_structured_tool():
    """Test that BaseTool.to_structured_tool propagates cache_function."""
    from crewai.tools import BaseTool

    def no_cache(_args: dict, _result: str) -> bool:
        return False

    class MyCacheTool(BaseTool):
        name: str = "cache_test"
        description: str = "tool for testing cache passthrough"

        def _run(self, query: str = "") -> str:
            return "result"

    my_tool = MyCacheTool()
    my_tool.cache_function = no_cache  # type: ignore[assignment]
    structured = my_tool.to_structured_tool()

    assert structured.cache_function is no_cache


def test_from_function(basic_function):
    """Test creating tool from function"""
    tool = CrewStructuredTool.from_function(
        func=basic_function, name="test_tool", description="Test description"
    )

    assert tool.name == "test_tool"
    assert tool.description == "Test description"
    assert tool.func == basic_function
    assert isinstance(tool.args_schema, type(BaseModel))


class StructuredOutput(BaseModel):
    value: str
    count: int


class StructuredOutputList(RootModel[list[StructuredOutput]]):
    pass


def _build_explicit_structured_value(value: str) -> dict[str, object]:
    """Build a value."""
    return {"value": value, "count": 1}


def _build_inferred_structured_value(value: str) -> StructuredOutput:
    """Build a value."""
    return StructuredOutput(value=value, count=1)


def _build_structured_values(value: str) -> StructuredOutputList:
    """Build values."""
    return StructuredOutputList([StructuredOutput(value=value, count=1)])


def _build_plain_structured_value(value: str) -> dict[str, object]:
    """Build a value."""
    return {"value": value, "count": 1}


@pytest.mark.parametrize(
    ("func", "result_schema", "expected_raw", "expected_agent_payload"),
    [
        pytest.param(
            _build_explicit_structured_value,
            StructuredOutput,
            {"value": "crew", "count": 1},
            {"value": "crew", "count": 1},
            id="explicit-schema",
        ),
        pytest.param(
            _build_inferred_structured_value,
            None,
            StructuredOutput(value="crew", count=1),
            {"value": "crew", "count": 1},
            id="inferred-base-model",
        ),
        pytest.param(
            _build_structured_values,
            None,
            StructuredOutputList([StructuredOutput(value="crew", count=1)]),
            [{"value": "crew", "count": 1}],
            id="inferred-root-model",
        ),
    ],
)
def test_from_function_returns_raw_result_and_json_agent_text(
    func,
    result_schema,
    expected_raw,
    expected_agent_payload,
):
    kwargs = {"result_schema": result_schema} if result_schema is not None else {}
    tool = CrewStructuredTool.from_function(
        func=func,
        name="build_value",
        **kwargs,
    )

    raw_result = tool.invoke({"value": "crew"})

    assert raw_result == expected_raw
    assert json.loads(tool.format_output_for_agent(raw_result)) == (
        expected_agent_payload
    )


def test_from_function_does_not_infer_non_pydantic_result_schema():
    tool = CrewStructuredTool.from_function(
        func=_build_plain_structured_value,
        name="build_value",
    )

    raw_result = tool.invoke({"value": "crew"})

    assert raw_result == {"value": "crew", "count": 1}
    assert tool.format_output_for_agent(raw_result) == str(raw_result)


def test_invalid_typed_output_warns_and_uses_string_agent_text():
    def build_value(value: str) -> dict[str, object]:
        """Build a value."""
        return {"value": value, "count": "wrong"}

    tool = CrewStructuredTool.from_function(
        func=build_value,
        name="build_value",
        result_schema=StructuredOutput,
    )
    raw_result = tool.invoke({"value": "crew"})

    with pytest.warns(
        RuntimeWarning, match="Failed to validate or serialize"
    ) as warnings:
        agent_text = tool.format_output_for_agent(raw_result)

    assert raw_result == {"value": "crew", "count": "wrong"}
    assert agent_text == str(raw_result)
    warning_message = str(warnings[0].message)
    assert "ValidationError" in warning_message
    assert "wrong" not in warning_message


def test_validate_function_signature(basic_function, schema_class):
    """Test function signature validation"""
    tool = CrewStructuredTool(
        name="test_tool",
        description="Test tool",
        func=basic_function,
        args_schema=schema_class,
    )

    tool._validate_function_signature()


@pytest.mark.asyncio
async def test_ainvoke(basic_function):
    """Test asynchronous invocation"""
    tool = CrewStructuredTool.from_function(func=basic_function, name="test_tool")

    result = await tool.ainvoke(input={"param1": "test"})
    assert result == "test 0"


@pytest.mark.asyncio
async def test_ainvoke_runs_a_sync_tool_in_the_callers_context():
    """A sync tool runs on another thread, and still sees the caller's context
    variables, such as the run's platform integration token."""
    import threading

    from crewai.context import get_platform_integration_token, platform_context

    seen: dict[str, object] = {}

    def lookup(param1: str) -> str:
        """Report the token and thread this call sees."""
        seen["token"] = get_platform_integration_token()
        seen["thread"] = threading.get_ident()
        return param1

    tool = CrewStructuredTool.from_function(func=lookup, name="lookup")

    with platform_context("run-token"):
        result = await tool.ainvoke(input={"param1": "ok"})

    assert result == "ok"
    assert seen["token"] == "run-token"
    assert seen["thread"] != threading.get_ident()


def test_parse_args_dict(basic_function):
    """Test parsing dictionary arguments"""
    tool = CrewStructuredTool.from_function(func=basic_function, name="test_tool")

    parsed = tool._parse_args({"param1": "test", "param2": 42})
    assert parsed["param1"] == "test"
    assert parsed["param2"] == 42


def test_parse_args_string(basic_function):
    """Test parsing string arguments"""
    tool = CrewStructuredTool.from_function(func=basic_function, name="test_tool")

    parsed = tool._parse_args('{"param1": "test", "param2": 42}')
    assert parsed["param1"] == "test"
    assert parsed["param2"] == 42


def test_complex_types():
    """Test handling of complex parameter types"""

    def complex_func(nested: dict, items: list) -> str:
        """Process complex types."""
        return f"Processed {len(items)} items with {len(nested)} nested keys"

    tool = CrewStructuredTool.from_function(
        func=complex_func, name="test_tool", description="Test complex types"
    )
    result = tool.invoke({"nested": {"key": "value"}, "items": [1, 2, 3]})
    assert result == "Processed 3 items with 1 nested keys"


def test_schema_inheritance():
    """Test tool creation with inherited schema"""

    def extended_func(base_param: str, extra_param: int) -> str:
        """Test function with inherited schema."""
        return f"{base_param} {extra_param}"

    class BaseSchema(BaseModel):
        base_param: str

    class ExtendedSchema(BaseSchema):
        extra_param: int

    tool = CrewStructuredTool.from_function(
        func=extended_func, name="test_tool", args_schema=ExtendedSchema
    )

    result = tool.invoke({"base_param": "test", "extra_param": 42})
    assert result == "test 42"


def test_default_values_in_schema():
    """Test handling of default values in schema"""

    def default_func(
        required_param: str,
        optional_param: str = "default",
        nullable_param: int | None = None,
    ) -> str:
        """Test function with default values."""
        return f"{required_param} {optional_param} {nullable_param}"

    tool = CrewStructuredTool.from_function(
        func=default_func, name="test_tool", description="Test defaults"
    )

    result = tool.invoke({"required_param": "test"})
    assert result == "test default None"

    result = tool.invoke(
        {"required_param": "test", "optional_param": "custom", "nullable_param": 42}
    )
    assert result == "test custom 42"


@pytest.fixture
def custom_tool_decorator():
    from crewai.tools import tool

    @tool("custom_tool", result_as_answer=True)
    async def custom_tool():
        """This is a tool that does something"""
        return "Hello World from Custom Tool"

    return custom_tool


@pytest.fixture
def custom_tool():
    from crewai.tools import BaseTool

    class CustomTool(BaseTool):
        name: str = "my_tool"
        description: str = "This is a tool that does something"
        result_as_answer: bool = True

        async def _run(self):
            return "Hello World from Custom Tool"

    return CustomTool()


def build_simple_crew(tool):
    from crewai import Agent, Crew, Task

    agent1 = Agent(
        role="Simple role",
        goal="Simple goal",
        backstory="Simple backstory",
        tools=[tool],
    )

    say_hi_task = Task(
        description="Use the custom tool result as answer.",
        agent=agent1,
        expected_output="Use the tool result",
    )

    return Crew(agents=[agent1], tasks=[say_hi_task])


@pytest.mark.vcr()
def test_async_tool_using_within_isolated_crew(custom_tool):
    crew = build_simple_crew(custom_tool)
    result = crew.kickoff()

    assert result.raw == "Hello World from Custom Tool"


@pytest.mark.vcr()
def test_async_tool_using_decorator_within_isolated_crew(custom_tool_decorator):
    crew = build_simple_crew(custom_tool_decorator)
    result = crew.kickoff()

    assert result.raw == "Hello World from Custom Tool"


@pytest.mark.vcr()
def test_async_tool_within_flow(custom_tool):
    from crewai.flow.flow import Flow

    class StructuredExampleFlow(Flow):
        from crewai.flow.flow import start

        @start()
        async def start(self):
            crew = build_simple_crew(custom_tool)
            return await crew.kickoff_async()

    flow = StructuredExampleFlow()
    result = flow.kickoff()
    assert result.raw == "Hello World from Custom Tool"


@pytest.mark.vcr()
def test_async_tool_using_decorator_within_flow(custom_tool_decorator):
    from crewai.flow.flow import Flow

    class StructuredExampleFlow(Flow):
        from crewai.flow.flow import start

        @start()
        async def start(self):
            crew = build_simple_crew(custom_tool_decorator)
            return await crew.kickoff_async()

    flow = StructuredExampleFlow()
    result = flow.kickoff()
    assert result.raw == "Hello World from Custom Tool"


def test_structured_tool_invoke_calls_func_only_once():
    """Test that CrewStructuredTool.invoke() calls the underlying function exactly once."""
    call_count = 0
    call_history = []

    def counting_function(param: str) -> str:
        """Function that tracks how many times it's called."""
        nonlocal call_count
        call_count += 1
        call_history.append(f"Call #{call_count} with param: {param}")
        return f"Result from call #{call_count}: {param}"

    tool = CrewStructuredTool.from_function(
        func=counting_function,
        name="direct_test_tool",
        description="Tool to test direct invoke() method",
    )

    result = tool.invoke({"param": "test_value"})

    # Critical assertions that would catch the duplicate execution bug
    assert call_count == 1, (
        f"DUPLICATE EXECUTION BUG: Function was called {call_count} times instead of 1. "
        f"This means CrewStructuredTool.invoke() has duplicate function calls. "
        f"Call history: {call_history}"
    )

    assert len(call_history) == 1, (
        f"Expected 1 call in history, got {len(call_history)}: {call_history}"
    )

    assert call_history[0] == "Call #1 with param: test_value", (
        f"Expected 'Call #1 with param: test_value', got: {call_history[0]}"
    )

    assert result == "Result from call #1: test_value", (
        f"Expected result from first call, got: {result}"
    )


def test_structured_tool_invoke_multiple_calls_increment_correctly():
    """Test multiple calls to invoke() to ensure each increments correctly."""
    call_count = 0

    def incrementing_function(value: int) -> int:
        nonlocal call_count
        call_count += 1
        return value + call_count

    tool = CrewStructuredTool.from_function(
        func=incrementing_function,
        name="incrementing_tool",
        description="Tool that increments on each call",
    )

    result1 = tool.invoke({"value": 10})
    assert call_count == 1, (
        f"After first invoke, expected call_count=1, got {call_count}"
    )
    assert result1 == 11, f"Expected 11 (10+1), got {result1}"

    result2 = tool.invoke({"value": 20})
    assert call_count == 2, (
        f"After second invoke, expected call_count=2, got {call_count}"
    )
    assert result2 == 22, f"Expected 22 (20+2), got {result2}"

    result3 = tool.invoke({"value": 30})
    assert call_count == 3, (
        f"After third invoke, expected call_count=3, got {call_count}"
    )
    assert result3 == 33, f"Expected 33 (30+3), got {result3}"


def test_structured_tool_invoke_with_side_effects():
    """Test that side effects only happen once per invoke() call."""
    side_effects = []

    def side_effect_function(action: str) -> str:
        side_effects.append(f"SIDE_EFFECT: {action} executed at call")
        return f"Action {action} completed"

    tool = CrewStructuredTool.from_function(
        func=side_effect_function,
        name="side_effect_tool",
        description="Tool with observable side effects",
    )

    result = tool.invoke({"action": "write_file"})

    assert len(side_effects) == 1, (
        f"SIDE EFFECT BUG: Expected 1 side effect, got {len(side_effects)}. "
        f"This indicates the function was called multiple times. "
        f"Side effects: {side_effects}"
    )

    assert side_effects[0] == "SIDE_EFFECT: write_file executed at call"
    assert result == "Action write_file completed"


def test_structured_tool_invoke_exception_handling():
    """Test that exceptions don't cause duplicate execution."""
    call_count = 0

    def failing_function(should_fail: bool) -> str:
        nonlocal call_count
        call_count += 1
        if should_fail:
            raise ValueError(f"Intentional failure on call #{call_count}")
        return f"Success on call #{call_count}"

    tool = CrewStructuredTool.from_function(
        func=failing_function, name="failing_tool", description="Tool that can fail"
    )

    result = tool.invoke({"should_fail": False})
    assert call_count == 1, f"Expected 1 call for success case, got {call_count}"
    assert result == "Success on call #1"

    call_count = 0

    with pytest.raises(ValueError, match="Intentional failure on call #1"):
        tool.invoke({"should_fail": True})

    assert call_count == 1
