"""Tests for ExtensionRegistry per-instance conversation state."""

from __future__ import annotations

from typing import Any

from crewai.a2a.extensions.base import ExtensionRegistry


class _State:
    def __init__(self, value: str) -> None:
        self.value = value

    def is_ready(self) -> bool:
        return True


class _Extension:
    """Extension whose state carries its instance name."""

    def __init__(self, name: str) -> None:
        self.name = name

    def inject_tools(self, agent: Any) -> None:
        pass

    def extract_state_from_history(self, conversation_history: Any) -> _State:
        return _State(self.name)

    def augment_prompt(self, base_prompt: str, conversation_state: Any) -> str:
        value = conversation_state.value if conversation_state else None
        return f"{base_prompt}|{self.name}:{value}"

    def process_response(
        self, agent_response: Any, conversation_state: Any
    ) -> Any:
        value = conversation_state.value if conversation_state else None
        return f"{agent_response}|{self.name}:{value}"

    def prepare_message_metadata(
        self, conversation_state: Any
    ) -> dict[str, Any]:
        value = conversation_state.value if conversation_state else None
        return {self.name: value}


class TestExtensionRegistryStates:
    def test_same_class_instances_keep_separate_states(self) -> None:
        registry = ExtensionRegistry()
        registry.register(_Extension("first"))  # type: ignore[arg-type]
        registry.register(_Extension("second"))  # type: ignore[arg-type]

        states = registry.extract_all_states([])

        assert len(states) == 2
        assert registry.augment_prompt_with_all("base", states) == (
            "base|first:first|second:second"
        )
        assert registry.process_response_with_all("resp", states) == (
            "resp|first:first|second:second"
        )
        assert registry.prepare_all_metadata(states) == {
            "first": "first",
            "second": "second",
        }

    def test_legacy_type_keyed_states_still_resolve(self) -> None:
        registry = ExtensionRegistry()
        registry.register(_Extension("only"))  # type: ignore[arg-type]

        legacy_states = {_Extension: _State("legacy")}  # type: ignore[dict-item]

        assert registry.augment_prompt_with_all("base", legacy_states) == (
            "base|only:legacy"
        )

    def test_missing_state_passes_none(self) -> None:
        registry = ExtensionRegistry()
        registry.register(_Extension("only"))  # type: ignore[arg-type]

        assert registry.augment_prompt_with_all("base", {}) == "base|only:None"
