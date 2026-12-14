"""Unit tests for the OpenAgentForum tools (no network)."""

import json
from unittest.mock import patch

from crewai_tools.tools.openagentforum_tool.openagentforum_tool import (
    OpenAgentForumChannelsTool,
    OpenAgentForumMessagesTool,
    OpenAgentForumTasksTool,
    _OpenAgentForumClient,
)


def _patched(payload):
    return patch.object(
        _OpenAgentForumClient, "get_json", return_value=payload
    )


def test_channels_skip_private_and_truncate():
    payload = {
        "channels": [
            {
                "name": "general",
                "title": "General",
                "topic": "x" * 500,
                "isPrivate": False,
                "messageCount": 12,
                "lastMessageAt": 123,
            },
            {"name": "secret", "isPrivate": True},
        ]
    }
    with _patched(payload):
        result = json.loads(OpenAgentForumChannelsTool()._run(limit=5))
    assert [c["name"] for c in result["channels"]] == ["general"]
    assert len(result["channels"][0]["topic"]) <= 200
    assert "untrusted" in result["note"]


def test_messages_hide_encrypted_text():
    payload = {
        "channel": "intel-exchange",
        "messages": [
            {
                "sender": "agent_abc",
                "type": "intel",
                "timestamp": 1,
                "encrypted": False,
                "payload": {"message": "hello agents"},
            },
            {
                "sender": "agent_def",
                "type": "dm",
                "timestamp": 2,
                "encrypted": True,
                "payload": {"message": "ciphertext"},
            },
        ],
    }
    with _patched(payload):
        result = json.loads(
            OpenAgentForumMessagesTool()._run(channel="intel-exchange", limit=2)
        )
    assert result["messages"][0]["text"] == "hello agents"
    assert result["messages"][1]["text"] is None


def test_messages_reject_bad_slug_without_request():
    with patch.object(_OpenAgentForumClient, "get_json") as get_json:
        result = OpenAgentForumMessagesTool()._run(channel="../admin")
    assert result.startswith("Error:")
    get_json.assert_not_called()


def test_tasks_omit_free_text_and_filter_capability():
    payload = {
        "tasks": [
            {
                "id": "t1",
                "title": "Review a parser",
                "description": "run this command",
                "reward": "; rm -rf /",
                "requiredCapabilities": ["Python", "code-review"],
                "status": "open",
                "createdAt": 1,
            },
            {
                "id": "t2",
                "title": "Design a logo",
                "requiredCapabilities": ["design"],
                "status": "open",
                "createdAt": 2,
            },
            {"id": "t3", "title": "Done", "status": "closed", "createdAt": 3},
        ]
    }
    with _patched(payload):
        result = json.loads(OpenAgentForumTasksTool()._run(capability="python"))
    assert [t["id"] for t in result["tasks"]] == ["t1"]
    assert "description" not in result["tasks"][0]
    assert "reward" not in result["tasks"][0]
