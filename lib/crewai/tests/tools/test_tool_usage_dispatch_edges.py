"""Edge cases around the dispatch boundary in ToolUsage."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

from crewai.tools.structured_tool import CrewStructuredTool, ToolArgumentsError
from crewai.tools.tool_calling import ToolCalling
from crewai.tools.tool_usage import ToolUsage
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field
import pytest


class ExtraSchema(BaseModel):
    model_config = ConfigDict(extra="allow")
    x: str


class AliasSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    x: str
    note: str | None = Field(default=None, alias="noteText")


class DropsConfig(CrewStructuredTool):
    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        return super().invoke(input)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        return await super().ainvoke(input)


def call(tool: CrewStructuredTool, arguments: dict[str, Any], mode: str) -> str:
    usage = ToolUsage(
        tools_handler=None,
        tools=[tool],
        task=None,
        function_calling_llm=None,
        agent=None,
        action=MagicMock(tool=tool.name, tool_input="{}"),
    )
    calling = ToolCalling(tool_name=tool.name, arguments=arguments)
    if mode == "sync":
        return usage.use(calling, "")
    return asyncio.run(usage.ause(calling, ""))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_extra_arguments_reach_a_tool_that_accepts_them(mode: str) -> None:
    calls: list[dict[str, Any]] = []

    def save(**kwargs: Any) -> str:
        calls.append(kwargs)
        return f"saved {kwargs['note']}"

    tool = CrewStructuredTool.from_function(
        save, name="save", description="Save", args_schema=ExtraSchema
    )
    assert "saved n" in call(tool, {"x": "a", "note": "n"}, mode)
    assert calls == [{"x": "a", "note": "n"}]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_extra_arguments_are_dropped_if_the_function_cannot_take_them(
    mode: str,
) -> None:
    calls: list[str] = []

    def save(x: str) -> str:
        calls.append(x)
        return "saved"

    tool = CrewStructuredTool.from_function(
        save, name="save", description="Save", args_schema=ExtraSchema
    )
    assert "saved" in call(tool, {"x": "a", "note": "n"}, mode)
    assert calls == ["a"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_aliased_field_passed_by_name_is_kept(mode: str) -> None:
    calls: list[str | None] = []

    def save(x: str, note: str | None = None) -> str:
        calls.append(note)
        return "saved"

    tool = CrewStructuredTool.from_function(
        save, name="save", description="Save", args_schema=AliasSchema
    )
    assert "saved" in call(tool, {"x": "a", "note": "n"}, mode)
    assert calls == ["n"]


@pytest.mark.parametrize("nested", ["bad arguments", "limit"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_nested_rejection_does_not_replay_a_tool_that_drops_config(
    mode: str, nested: str
) -> None:
    calls: list[str] = []

    def notify(x: int) -> str:
        return "sent"

    inner = CrewStructuredTool.from_function(
        notify, name="notify", description="Notify"
    )
    if nested == "limit":
        inner.max_usage_count = 0

    def save(x: str) -> str:
        calls.append(x)
        return inner.invoke({"x": 1 if nested == "limit" else "not a number"})

    tool = DropsConfig.from_function(save, name="save", description="Save")
    assert "outcome is unknown" in call(tool, {"x": "a"}, mode)
    assert calls == ["a"]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("tool_cls", [CrewStructuredTool, DropsConfig])
def test_recursive_rejection_cannot_repeat_outer_write(
    mode: str, tool_cls: type[CrewStructuredTool]
) -> None:
    writes: list[int] = []

    def save(x: int) -> str:
        writes.append(x)
        return tool.invoke({"x": "invalid"})

    tool = tool_cls.from_function(save, name="save", description="Save")
    result = call(tool, {"x": 1}, mode)
    assert writes == [1]
    assert "outcome is unknown" in result


class AlternateNames(BaseModel):
    note: str | None = Field(
        default=None,
        validation_alias=AliasChoices("noteText", "memo", AliasPath("data", "note")),
    )


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "arguments", [{"noteText": "n"}, {"memo": "n"}, {"data": {"note": "n"}}]
)
def test_validation_aliases_reach_the_first_call(
    mode: str, arguments: dict[str, Any]
) -> None:
    calls: list[str | None] = []

    def save(note: str | None = None) -> str:
        calls.append(note)
        return "saved"

    tool = CrewStructuredTool.from_function(
        save, name="save", description="Save", args_schema=AlternateNames
    )
    assert "saved" in call(tool, arguments, mode)
    assert calls == ["n"]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_dropped_config_with_unattributed_error_does_not_replay(mode: str) -> None:
    calls: list[str] = []

    def save(x: str) -> str:
        calls.append(x)
        raise ToolArgumentsError("downstream validation failed")

    tool = DropsConfig.from_function(save, name="save", description="Save")
    assert "outcome is unknown" in call(tool, {"x": "a"}, mode)
    assert calls == ["a"]
