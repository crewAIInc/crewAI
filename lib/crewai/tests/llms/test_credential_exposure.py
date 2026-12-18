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


def test_bedrock_credentials_hidden_and_usable() -> None:
    from crewai.llms.providers.bedrock.completion import BedrockCompletion

    llm = BedrockCompletion(
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        aws_access_key_id="AKIA-test-id",
        aws_secret_access_key="aws-test-secret",
        aws_session_token="aws-test-token",
        region_name="us-east-1",
    )
    exposed = repr(llm) + str(llm.model_dump()) + llm.model_dump_json()
    for value in ("AKIA-test-id", "aws-test-secret", "aws-test-token"):
        assert value not in exposed
    assert llm.aws_secret_access_key == "aws-test-secret"
