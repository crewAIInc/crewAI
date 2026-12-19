"""Offline tests for BattleTrainingTool (mock MCP transport, no network)."""

import json

from crewai_tools.tools.battle_training_tool.battle_training_tool import (
    READ_ONLY_ACTIONS,
    BattleTrainingTool,
)
import httpx


def _tool_with_handler(handler) -> BattleTrainingTool:
    tool = BattleTrainingTool()
    tool._http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return tool


def _rpc(request: httpx.Request) -> dict:
    return json.loads(request.content.decode())


def test_allowlist_is_read_only():
    for write_action in (
        "create_account",
        "create_bot",
        "upload_version",
        "enrol_ladder",
        "scrimmage",
        "set_bot_x",
        "set_operator_x",
    ):
        assert write_action not in READ_ONLY_ACTIONS


def test_write_action_refused_without_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be made for a write action")

    tool = _tool_with_handler(handler)
    result = tool._run(action="create_bot")
    assert "read-only" in result


def test_list_ladders_json_flow():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = _rpc(request)
        seen.append(payload["method"])
        if payload["method"] == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"protocolVersion": "2025-03-26"},
                },
                headers={"mcp-session-id": "session-123"},
            )
        if payload["method"] == "notifications/initialized":
            assert request.headers.get("mcp-session-id") == "session-123"
            return httpx.Response(202)
        assert payload["params"] == {"name": "list_ladders", "arguments": {}}
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "result": {
                    "content": [{"type": "text", "text": "ladder: main, 42 bots"}],
                    "isError": False,
                },
            },
        )

    tool = _tool_with_handler(handler)
    assert tool._run(action="list_ladders") == "ladder: main, 42 bots"
    assert seen == ["initialize", "notifications/initialized", "tools/call"]


def test_sse_response_and_arguments_passthrough():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = _rpc(request)
        if payload["method"] == "initialize":
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": 1, "result": {}}
            )
        if payload["method"] == "notifications/initialized":
            return httpx.Response(202)
        assert payload["params"]["arguments"] == {"bot": "abc"}
        body = (
            "event: message\n"
            'data: {"jsonrpc": "2.0", "id": 2, "result": '
            '{"content": [{"type": "text", "text": "bot abc: rating 1500"}]}}\n\n'
        )
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    tool = _tool_with_handler(handler)
    assert tool._run(action="get_bot", arguments={"bot": "abc"}) == (
        "bot abc: rating 1500"
    )


def test_structured_content_and_tool_error():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = _rpc(request)
        if payload["method"] == "initialize":
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": 1, "result": {}}
            )
        if payload["method"] == "notifications/initialized":
            return httpx.Response(202)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "result": {
                    "content": [{"type": "text", "text": "unknown ladder"}],
                    "isError": True,
                },
            },
        )

    tool = _tool_with_handler(handler)
    result = tool._run(action="get_ladder", arguments={"ladder": "nope"})
    assert result.startswith("battle.training returned an error:")
    assert "unknown ladder" in result


def test_rpc_error_and_http_failure_are_reported_not_raised():
    def rpc_error_handler(request: httpx.Request) -> httpx.Response:
        payload = _rpc(request)
        if payload["method"] == "initialize":
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": 1, "result": {}}
            )
        if payload["method"] == "notifications/initialized":
            return httpx.Response(202)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "error": {"code": -32602, "message": "bad arguments"},
            },
        )

    tool = _tool_with_handler(rpc_error_handler)
    assert "bad arguments" in tool._run(action="get_bot")

    def http_error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    tool = _tool_with_handler(http_error_handler)
    assert "query failed" in tool._run(action="list_ladders")
