"""Provider credentials must not leak from an LLM's repr or serialized form."""

import pytest

from crewai import LLM

SECRET = "sk-test-secret-value"


@pytest.fixture
def llm() -> LLM:
    return LLM(model="gpt-4o-mini", api_key=SECRET)


def test_api_key_hidden_from_repr_and_str(llm: LLM) -> None:
    assert SECRET not in repr(llm)
    assert SECRET not in str(llm)


def test_api_key_hidden_from_serialization(llm: LLM) -> None:
    assert SECRET not in str(llm.model_dump())
    assert SECRET not in llm.model_dump_json()
    assert "api_key" not in llm.model_dump()


def test_api_key_still_usable(llm: LLM) -> None:
    assert llm.api_key == SECRET
    assert llm.model_copy().api_key == SECRET
