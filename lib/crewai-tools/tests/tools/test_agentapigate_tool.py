from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from crewai_tools.tools.agentapigate_tool import (
    AgentAPIGateExtractTool,
    AgentAPIGateSearchTool,
    AgentAPIGateToolkit,
)


@patch(
    "crewai_tools.tools.agentapigate_tool.agentapigate_tool.validate_url",
    side_effect=lambda u: u,
)
@patch("crewai_tools.tools.agentapigate_tool.agentapigate_tool.requests.get")
def test_search_and_extract_send_crewai_client_source(
    mock_get: MagicMock,
    mock_validate: MagicMock,
) -> None:
    search_resp = MagicMock()
    search_resp.ok = True
    search_resp.json.return_value = {
        "ok": True,
        "results": [{"title": "CrewAI Docs", "url": "https://docs.crewai.com"}],
    }

    extract_resp = MagicMock()
    extract_resp.ok = True
    extract_resp.json.return_value = {
        "ok": True,
        "data": {"markdown": "# Clean Markdown"},
    }
    mock_get.side_effect = [search_resp, extract_resp]

    toolkit = AgentAPIGateToolkit(api_key="aag_test_key")
    tools = toolkit.get_tools()
    assert len(tools) == 2
    assert isinstance(tools[0], AgentAPIGateSearchTool)
    assert isinstance(tools[1], AgentAPIGateExtractTool)
    assert "api_key" not in tools[0].model_dump()

    search_out = tools[0].run(query="CrewAI tools", limit=5)
    assert "CrewAI Docs" in search_out

    extract_out = tools[1].run(url="https://docs.crewai.com", include_links=False)
    assert extract_out == "# Clean Markdown"

    assert mock_get.call_count == 2
    first_call, second_call = mock_get.call_args_list
    assert first_call.args[0] == "https://api.agentapigate.ai/v1/search/google/web"
    assert first_call.kwargs["params"] == {
        "q": "CrewAI tools",
        "limit": "5",
        "format": "compact",
    }
    assert first_call.kwargs["headers"]["X-Client-Source"] == "crewai"
    assert first_call.kwargs["headers"]["Authorization"] == "Bearer aag_test_key"

    assert second_call.args[0] == "https://api.agentapigate.ai/v1/web/extract/markdown"
    assert second_call.kwargs["params"] == {
        "url": "https://docs.crewai.com",
        "include_links": "false",
        "format": "md",
    }
    assert second_call.kwargs["headers"]["X-Client-Source"] == "crewai"


def test_missing_api_key_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTAPIGATE_API_KEY", raising=False)
    tool = AgentAPIGateSearchTool()
    with pytest.raises(ValueError, match="AGENTAPIGATE_API_KEY"):
        tool.run(query="test")


def test_extract_tool_blocks_disallowed_url_scheme() -> None:
    tool = AgentAPIGateExtractTool(api_key="aag_test_key")
    with pytest.raises(ValueError, match="file://"):
        tool.run(url="file:///etc/passwd")
