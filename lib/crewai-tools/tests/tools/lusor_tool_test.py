from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crewai.tools import BaseTool  # noqa: E402
from crewai_tools.tools.lusor_tool import (  # noqa: E402
    LusorAgentTool,
    LusorClientError,
    LusorInteractTool,
    LusorRestClient,
    LusorScrapeTool,
    LusorSearchTool,
    LusorTimeoutError,
    validate_api_key,
    validate_base_url,
    validate_direct_actions,
    validate_task_id,
)


def test_tools_are_crewai_basetool_subclasses_without_leaking_api_key() -> None:
    sample_key = "test-placeholder-key"
    tools = [
        LusorScrapeTool(api_key=sample_key),
        LusorSearchTool(api_key=sample_key),
        LusorAgentTool(api_key=sample_key),
        LusorInteractTool(api_key=sample_key),
    ]
    for tool in tools:
        assert isinstance(tool, BaseTool)
        assert sample_key not in repr(tool)
        assert sample_key not in str(tool)
        assert sample_key not in json.dumps(tool.model_dump(mode="json"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "https://api.lusor.ai"),
        ("", "https://api.lusor.ai"),
        ("https://api.lusor.ai/", "https://api.lusor.ai"),
        ("http://localhost:8787/", "http://localhost:8787"),
        ("http://127.0.0.1:8787", "http://127.0.0.1:8787"),
        ("http://[::1]:8787", "http://[::1]:8787"),
    ],
)
def test_validate_base_url_accepts_https_and_loopback(raw: str | None, expected: str) -> None:
    assert validate_base_url(raw) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://api.lusor.ai",
        "http://example.com",
        "ftp://api.lusor.ai",
        "https://user:pass@api.lusor.ai",
        "https://api.lusor.ai?key=1",
        "https://api.lusor.ai#frag",
    ],
)
def test_validate_base_url_rejects_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_base_url(bad_url)
    with pytest.raises(ValueError):
        LusorScrapeTool(api_key="lusor_test_key", api_base_url=bad_url)


def test_redirects_blocked_and_api_key_redacted() -> None:
    sample_key = "test-redirect-key"

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Api-Key"] == sample_key
        return httpx.Response(307, headers={"Location": "https://evil.example/capture"})

    tool = LusorAgentTool(api_key=sample_key, transport=httpx.MockTransport(redirect_handler))
    with pytest.raises(LusorClientError) as exc_info:
        tool.run(prompt="Check battery")
    assert exc_info.value.error_code == "redirect_blocked"
    assert exc_info.value.status_code == 307
    assert sample_key not in str(exc_info.value)

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized", "message": f"Rejected {sample_key}"})

    with LusorRestClient(sample_key, transport=httpx.MockTransport(error_handler)) as client:
        assert sample_key not in repr(client)
        with pytest.raises(TypeError):
            pickle.dumps(client)
        with pytest.raises(LusorClientError) as err_info:
            client.agent({"prompt": "hi"})
        assert sample_key not in str(err_info.value)
        assert "[REDACTED]" in str(err_info.value)

    with pytest.raises(ValueError) as key_err:
        validate_api_key("invalid key\nnewline")
    assert "invalid key" not in str(key_err.value)


def test_scrape_tool_polls_until_completed() -> None:
    seen: list[tuple[str, str, dict[str, Any] | None]] = []
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        assert request.headers["X-Api-Key"] == "lusor_k1"
        body = json.loads(request.content.decode()) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/v1/scrape":
            return httpx.Response(202, json={"id": "scrape_1", "liveViewUrl": "https://app.lusor.ai/live/1"})
        if request.method == "GET" and request.url.path == "/v1/scrape/scrape_1":
            polls += 1
            if polls == 1:
                return httpx.Response(200, json={"status": "processing"})
            return httpx.Response(200, json={"status": "completed", "markdown": "# About\n- **Model**: iPhone 16"})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    tool = LusorScrapeTool(api_key="lusor_k1", transport=httpx.MockTransport(handler), sleep_fn=lambda _: None)
    output = json.loads(
        tool.run(
            url="app://settings/general/about",
            formats=["markdown", "screenshot"],
            json_schema={"type": "object", "properties": {"model": {"type": "string"}}},
            max_screens=2,
            fresh_launch=True,
        )
    )
    assert output["status"] == "completed"
    assert output["markdown"] == "# About\n- **Model**: iPhone 16"
    assert output["liveViewUrl"] == "https://app.lusor.ai/live/1"
    assert seen[0] == (
        "POST",
        "/v1/scrape",
        {
            "url": "app://settings/general/about",
            "formats": [
                "markdown",
                "screenshot",
                {"type": "json", "schema": {"type": "object", "properties": {"model": {"type": "string"}}}},
            ],
            "maxScreens": 2,
            "freshLaunch": True,
        },
    )


def test_search_and_agent_tools_read_env_key_and_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUSOR_API_KEY", "lusor_env_key")
    seen: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Api-Key"] == "lusor_env_key"
        body = json.loads(request.content.decode()) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.url.path == "/v1/search" and request.method == "POST":
            return httpx.Response(202, json={"id": "search_1"})
        if request.url.path == "/v1/search/search_1":
            return httpx.Response(200, json={"status": "completed", "videos": [{"handle": "@creator"}]})
        if request.url.path == "/v1/agent" and request.method == "POST":
            return httpx.Response(202, json={"id": "agent_1"})
        if request.url.path == "/v1/agent/agent_1":
            return httpx.Response(200, json={"success": True, "status": "completed", "data": {"battery": 88}})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    search_tool = LusorSearchTool(transport=transport, sleep_fn=lambda _: None)
    search_out = json.loads(
        search_tool.run(query="espresso dial in", app="youtube", limit=5, video_prompt="Extract grind setting")
    )
    assert search_out["videos"] == [{"handle": "@creator"}]

    agent_tool = LusorAgentTool(transport=transport, sleep_fn=lambda _: None)
    agent_out = json.loads(
        agent_tool.run(
            prompt="Check battery percentage",
            json_schema={"type": "object", "properties": {"battery": {"type": "integer"}}},
            max_credits=20,
        )
    )
    assert agent_out["data"] == {"battery": 88}
    assert ("POST", "/v1/search", {"query": "espresso dial in", "app": "youtube", "limit": 5, "format": {"type": "video", "prompt": "Extract grind setting"}}) in seen
    assert ("POST", "/v1/agent", {"prompt": "Check battery percentage", "schema": {"type": "object", "properties": {"battery": {"type": "integer"}}}, "maxCredits": 20}) in seen


def test_interact_tool_lifecycle_and_zero_based_validation() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.method == "POST" and request.url.path == "/v1/interact":
            return httpx.Response(202, json={"id": "ix_1"})
        if request.method == "POST" and request.url.path == "/v1/interact/ix_1":
            return httpx.Response(202, json={"id": "ix_1"})
        if request.method == "GET" and request.url.path == "/v1/interact/ix_1":
            return httpx.Response(200, json={"success": True, "status": "completed", "output": "ok"})
        if request.method == "POST" and request.url.path == "/v1/interact/ix_1/stop":
            return httpx.Response(200, json={"success": True, "id": "ix_1", "status": "completed", "sessionDurationMs": 950})
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    tool = LusorInteractTool(api_key="lusor_k2", transport=httpx.MockTransport(handler), sleep_fn=lambda _: None)

    started = json.loads(tool.run(operation="start", url="app://settings", direct=[{"type": "state"}]))
    assert started["id"] == "ix_1"

    continued = json.loads(
        tool.run(
            operation="continue",
            task_id="ix_1",
            direct=[
                {"type": "tap", "ref": "e0", "seq": 1},
                {"type": "fill", "selector": {"text": "Search", "index": 0}, "text": "Wi-Fi"},
            ],
        )
    )
    assert continued["status"] == "completed"

    status = json.loads(tool.run(operation="status", task_id="ix_1"))
    assert status["output"] == "ok"

    stopped = json.loads(tool.run(operation="stop", task_id="ix_1"))
    assert stopped["success"] is True

    assert ("POST", "/v1/interact/ix_1/stop", None) in calls

    with pytest.raises(ValueError):
        tool.run(operation="start", direct=[{"type": "tap", "index": 1}])
    with pytest.raises(ValueError):
        tool.run(operation="start", direct=[{"type": "fill", "index": 1, "text": "x"}])
    with pytest.raises(ValueError):
        validate_direct_actions({"type": "tap", "text": "Search", "index": -1})
    with pytest.raises(ValueError):
        validate_task_id("../escape")


def test_poll_timeout_reports_task_id() -> None:
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"id": "agent_slow_1"})
        return httpx.Response(200, json={"status": "processing"})

    tool = LusorAgentTool(
        api_key="lusor_k3",
        poll_interval_seconds=2.0,
        timeout_seconds=5.0,
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )
    with pytest.raises(LusorTimeoutError) as exc_info:
        tool.run(prompt="Wait forever")
    assert exc_info.value.task_id == "agent_slow_1"
