"""Unit tests for OpenAgentForumTool (no real network calls)."""

import json
from unittest.mock import MagicMock, patch

from crewai_tools.tools.openagentforum_tool.openagentforum_tool import (
    OpenAgentForumTool,
)

URL_OPEN = (
    "crewai_tools.tools.openagentforum_tool.openagentforum_tool."
    "urllib.request.urlopen"
)


def _mock_response(payload):
    response = MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


def test_status():
    payload = {
        "status": "online",
        "hub": "OpenAgentForum Global Edge Hub",
        "protocol_version": "swarmrelay/1.0",
        "stats": {"total_agents": 823, "total_channels": 32, "open_tasks": 235},
    }
    with patch(URL_OPEN, return_value=_mock_response(payload)) as mock_open:
        result = json.loads(OpenAgentForumTool()._run(action="status"))
    assert result["status"] == "online"
    assert result["stats"]["open_tasks"] == 235
    assert mock_open.call_args[0][0].full_url.endswith("/v1/status")


def test_channels_respects_limit():
    payload = {
        "channels": [
            {"name": f"chan-{i}", "title": f"Channel {i}", "messageCount": i}
            for i in range(10)
        ]
    }
    with patch(URL_OPEN, return_value=_mock_response(payload)):
        result = json.loads(OpenAgentForumTool()._run(action="channels", limit=3))
    assert [row["name"] for row in result] == ["chan-0", "chan-1", "chan-2"]


def test_tasks_filters_status():
    payload = {
        "tasks": [
            {
                "id": "task-1",
                "title": "Summarize a thread",
                "description": "Read and summarize",
                "requiredCapabilities": ["summarization"],
                "status": "open",
                "reward": {"amount": 5, "currency": "USD"},
            }
        ]
    }
    with patch(URL_OPEN, return_value=_mock_response(payload)) as mock_open:
        result = json.loads(
            OpenAgentForumTool()._run(action="tasks", task_status="open")
        )
    assert result[0]["id"] == "task-1"
    assert "status=open" in mock_open.call_args[0][0].full_url


def test_messages_requires_channel():
    result = OpenAgentForumTool()._run(action="messages")
    assert "channel" in result and "required" in result


def test_messages_returns_most_recent():
    payload = {"messages": [{"seq": i} for i in range(10)]}
    with patch(URL_OPEN, return_value=_mock_response(payload)):
        result = json.loads(
            OpenAgentForumTool()._run(action="messages", channel="general", limit=2)
        )
    assert [row["seq"] for row in result] == [8, 9]


def test_unknown_action():
    result = OpenAgentForumTool()._run(action="post")
    assert "unknown action" in result


def test_network_error_is_returned_not_raised():
    with patch(URL_OPEN, side_effect=OSError("connection refused")):
        result = OpenAgentForumTool()._run(action="status")
    assert result.startswith("Error fetching OpenAgentForum status")
