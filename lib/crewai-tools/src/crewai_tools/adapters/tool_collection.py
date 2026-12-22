from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Generic, Self, TypeVar

from crewai.tools import BaseTool


T = TypeVar("T", bound=BaseTool)


class ToolCollection(list[T], Generic[T]):
    """A collection of tools that can be accessed by index or name.

    This class extends the built-in list to provide dictionary-like
    access to tools based on their name property.

    Usage:
        tools = ToolCollection(list_of_tools)
        # Access by index (regular list behavior)
        first_tool = tools[0]
        # Access by name (new functionality)
        search_tool = tools["search"]
    """

    def __init__(self, tools: list[T] | None = None):
        super().__init__(tools or [])
        self._name_cache: dict[str, T] = {}
        self._build_name_cache()

    def _build_name_cache(self) -> None:
        # Later tools win a duplicate name. Rebuilding after every
        # mutation (rather than patching entries) keeps the cache in
        # sync with the list by construction: removing the winning
        # duplicate restores the shadowed one, and inherited list
        # mutations cannot leave stale entries behind.
        self._name_cache = {tool.name.lower(): tool for tool in self}

    def __getitem__(self, key: int | str) -> T:  # type: ignore[override]
        if isinstance(key, str):
            return self._name_cache[key.lower()]
        result: T = super().__getitem__(key)  # type: ignore[arg-type]
        return result

    def __setitem__(self, index: int | slice, value: Any) -> None:  # type: ignore[override]
        super().__setitem__(index, value)
        self._build_name_cache()

    def __delitem__(self, index: int | slice) -> None:  # type: ignore[override]
        super().__delitem__(index)
        self._build_name_cache()

    def __iadd__(self, tools: Iterable[T]) -> Self:  # type: ignore[override]
        super().__iadd__(tools)
        self._build_name_cache()
        return self

    def __imul__(self, count: int) -> Self:  # type: ignore[override]
        super().__imul__(count)
        self._build_name_cache()
        return self

    def append(self, tool: T) -> None:
        super().append(tool)
        self._build_name_cache()

    def extend(self, tools: Iterable[T]) -> None:  # type: ignore[override]
        super().extend(tools)
        self._build_name_cache()

    def insert(self, index: int, tool: T) -> None:  # type: ignore[override]
        super().insert(index, tool)
        self._build_name_cache()

    def remove(self, tool: T) -> None:
        super().remove(tool)
        self._build_name_cache()

    def pop(self, index: int = -1) -> T:  # type: ignore[override]
        tool: T = super().pop(index)
        self._build_name_cache()
        return tool

    def clear(self) -> None:
        super().clear()
        self._build_name_cache()

    def sort(self, **kwargs: Any) -> None:  # type: ignore[override]
        super().sort(**kwargs)
        self._build_name_cache()

    def reverse(self) -> None:
        super().reverse()
        self._build_name_cache()

    def filter_by_names(self, names: list[str] | None = None) -> ToolCollection[T]:
        if names is None:
            return self

        return ToolCollection(
            [
                tool
                for name in names
                if (tool := self._name_cache.get(name.lower())) is not None
            ]
        )

    def filter_where(self, func: Callable[[T], bool]) -> ToolCollection[T]:
        return ToolCollection([tool for tool in self if func(tool)])
