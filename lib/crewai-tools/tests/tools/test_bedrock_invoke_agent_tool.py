"""BedrockInvokeAgentTool must survive UTF-8 characters split across chunks.

The ``invoke_agent`` completion stream splits the response into arbitrary
byte chunks. Decoding each chunk on its own raises ``UnicodeDecodeError``
whenever a multi-byte character straddles a chunk boundary, losing the
whole completion.
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

from crewai_tools.aws.bedrock.agents.invoke_agent_tool import BedrockInvokeAgentTool
import pytest


def _install_fake_boto3(
    monkeypatch: pytest.MonkeyPatch, chunks: list[bytes]
) -> None:
    client = MagicMock()
    client.invoke_agent.return_value = {
        "completion": [{"chunk": {"bytes": chunk}} for chunk in chunks]
    }

    boto3 = ModuleType("boto3")
    boto3.client = lambda *args, **kwargs: client  # type: ignore[attr-defined]

    exceptions = ModuleType("botocore.exceptions")

    class ClientError(Exception):
        pass

    exceptions.ClientError = ClientError  # type: ignore[attr-defined]
    botocore = ModuleType("botocore")
    botocore.exceptions = exceptions  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)


def test_multibyte_character_split_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "你好世界，agent"
    raw = text.encode("utf-8")
    # Byte 4 falls inside the second 3-byte character.
    _install_fake_boto3(monkeypatch, [raw[:4], raw[4:]])

    tool = BedrockInvokeAgentTool(agent_id="agent", agent_alias_id="alias")

    assert tool._run("hi") == text


def test_ascii_chunks_still_join(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_boto3(monkeypatch, [b"hello ", b"world"])

    tool = BedrockInvokeAgentTool(agent_id="agent", agent_alias_id="alias")

    assert tool._run("hi") == "hello world"
