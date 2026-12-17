"""Regression tests for #10720: Gemini error propagation must not overwrite
the original exception cause (``raise e from e`` made ``err.__cause__ is err``
and dropped the underlying SDK cause from the traceback).
"""

from types import SimpleNamespace

import pytest
from google.genai import types

from crewai.llms.providers.gemini.completion import GeminiCompletion


def _sdk_error() -> RuntimeError:
    err = RuntimeError("sdk failure")
    err.__cause__ = ValueError("underlying transport error")
    return err


def _llm_with_client(client: SimpleNamespace) -> GeminiCompletion:
    llm = GeminiCompletion(model="gemini-2.0-flash-001", api_key="test-key")
    llm._client = client
    return llm


def test_sync_completion_preserves_exception_cause() -> None:
    err = _sdk_error()

    def generate_content(**kwargs: object) -> None:
        raise err

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    llm = _llm_with_client(client)

    with pytest.raises(RuntimeError) as excinfo:
        llm._handle_completion(contents=[], config=types.GenerateContentConfig())

    assert excinfo.value is err
    assert excinfo.value.__cause__ is not excinfo.value
    assert isinstance(excinfo.value.__cause__, ValueError)


@pytest.mark.asyncio
async def test_async_completion_preserves_exception_cause() -> None:
    err = _sdk_error()

    async def generate_content(**kwargs: object) -> None:
        raise err

    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    )
    llm = _llm_with_client(client)

    with pytest.raises(RuntimeError) as excinfo:
        await llm._ahandle_completion(contents=[], config=types.GenerateContentConfig())

    assert excinfo.value is err
    assert excinfo.value.__cause__ is not excinfo.value
    assert isinstance(excinfo.value.__cause__, ValueError)
