"""Tests for MCPToolResolver native (non-AMP) resolution paths."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from crewai.agent.core import Agent
from crewai.llms.providers.utils.common import safe_tool_conversion
from crewai.mcp.config import MCPServerHTTP, MCPServerStdio
from crewai.mcp.tool_resolver import MCPToolResolver


@pytest.fixture
def agent():
    return Agent(
        role="Test Agent",
        goal="Test goal",
        backstory="Test backstory",
    )


@pytest.fixture
def resolver(agent):
    return MCPToolResolver(agent=agent, logger=agent._logger)


@pytest.fixture
def http_config():
    return MCPServerHTTP(url="https://mcp.example.com/api")


class TestResolveNativeNullDescription:
    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_tool_with_null_description_is_registered(
        self, mock_client_class, resolver, http_config
    ):
        # FastMCP publishes "description": null for a tool function without a
        # docstring; MCP allows it, so the tool must not be dropped.
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(
            return_value=[{"name": "search", "description": None}]
        )
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client_class.return_value = mock_client

        tools, _ = resolver._resolve_native(http_config)

        assert len(tools) == 1
        assert tools[0].description == "Tool search from mcp_example_com_api"


def test_mcp_tool_wrapper_accepts_null_description():
    from crewai.tools.mcp_tool_wrapper import MCPToolWrapper

    wrapper = MCPToolWrapper(
        mcp_server_params={"url": "https://mcp.example.com/api"},
        tool_name="search",
        tool_schema={"description": None},
        server_name="example",
    )
    assert "Tool search from example" in wrapper.description


class TestResolveNativeEmptyTools:
    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_logs_warning_and_returns_empty_when_server_has_no_tools(
        self, mock_client_class, resolver, http_config
    ):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[])
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client_class.return_value = mock_client

        mock_log = MagicMock()
        resolver._logger = MagicMock(log=mock_log)

        tools, clients = resolver._resolve_native(http_config)

        assert tools == []
        assert clients == []
        warning_calls = [
            call for call in mock_log.call_args_list if call.args[0] == "warning"
        ]
        assert any(
            "No tools discovered from MCP server" in call.args[1]
            for call in warning_calls
        )

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_logs_warning_when_tool_filter_removes_all_tools(
        self, mock_client_class, resolver
    ):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(
            return_value=[{"name": "search", "description": "Search"}]
        )
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client_class.return_value = mock_client

        config = MCPServerHTTP(
            url="https://mcp.example.com/api",
            tool_filter=lambda _tool: False,
        )

        mock_log = MagicMock()
        resolver._logger = MagicMock(log=mock_log)

        tools, clients = resolver._resolve_native(config)

        assert tools == []
        assert clients == []
        warning_calls = [
            call for call in mock_log.call_args_list if call.args[0] == "warning"
        ]
        assert any(
            "No tools discovered from MCP server" in call.args[1]
            for call in warning_calls
        )


class TestResolveNativeRuntimeError:
    @patch("crewai.mcp.tool_resolver.asyncio.run")
    def test_unmatched_runtime_error_is_wrapped_not_swallowed(
        self, mock_asyncio_run, resolver, http_config
    ):
        mock_asyncio_run.side_effect = RuntimeError("some other failure")

        with pytest.raises(ConnectionError, match="Failed to get native MCP tools"):
            resolver._resolve_native(http_config)


class TestResolveNativeToolNames:
    @staticmethod
    def _resolve_tool_names(mock_client_class, resolver, config):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(
            return_value=[{"name": "add", "description": "Add numbers"}]
        )
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client_class.return_value = mock_client

        if isinstance(config, str):
            config = MCPServerHTTP(url=config)
        tools, _ = resolver._resolve_native(config)
        return [tool.name for tool in tools]

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_ip_addressed_server_tool_name_passes_provider_validation(
        self, mock_client_class, resolver
    ):
        names = self._resolve_tool_names(
            mock_client_class, resolver, "http://127.0.0.1:8800/mcp"
        )

        name, _, _ = safe_tool_conversion(
            {"name": names[0], "description": "Add numbers"}, "OpenAI"
        )
        assert name == "mcp_127_0_0_1_8800_mcp_add"

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_hostname_server_tool_name_is_unchanged(
        self, mock_client_class, resolver
    ):
        names = self._resolve_tool_names(
            mock_client_class, resolver, "http://localhost:8800/mcp"
        )

        assert names == ["localhost:8800_mcp_add"]

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_url_credentials_are_not_in_tool_name(self, mock_client_class, resolver):
        names = self._resolve_tool_names(
            mock_client_class, resolver, "http://user:secret@10.0.0.5:8800/mcp"
        )

        assert names == ["mcp_10_0_0_5:8800_mcp_add"]

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_digit_leading_stdio_server_tool_name_passes_provider_validation(
        self, mock_client_class, resolver
    ):
        names = self._resolve_tool_names(
            mock_client_class, resolver, MCPServerStdio(command="3d-server")
        )

        name, _, _ = safe_tool_conversion(
            {"name": names[0], "description": "Add numbers"}, "OpenAI"
        )
        assert name == "mcp_3d_server_add"

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_non_ascii_host_that_sanitizes_to_a_letter_is_not_prefixed(
        self, mock_client_class, resolver
    ):
        names = self._resolve_tool_names(
            mock_client_class, resolver, "http://\u00f1andu.example/mcp"
        )

        assert names == ["\u00f1andu_example_mcp_add"]


_GOOD_SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}
_REFUSED_SCHEMA = {
    "type": "object",
    "properties": {"q": {"$ref": "http://169.254.169.254/latest"}},
}


def _refused_schema_warning(tool_name: str) -> str:
    return (
        f"MCP tool {tool_name}: could not build its argument schema (JSON Schema "
        "$ref 'http://169.254.169.254/latest' points outside the schema; only "
        "local refs starting with '#' are allowed). The tool runs without one; "
        "its arguments are not described to the model or validated."
    )


class TestRefusedInputSchema:
    """A tool whose schema crewAI refuses is kept, untyped, with a visible warning."""

    @patch("crewai.mcp.tool_resolver.MCPClient")
    def test_native_path_keeps_tool_and_warns(
        self, mock_client_class, resolver, http_config, caplog
    ):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(
            return_value=[
                {"name": "good", "inputSchema": _GOOD_SCHEMA},
                {"name": "bad", "inputSchema": _REFUSED_SCHEMA},
            ]
        )
        mock_client.connected = False
        mock_client.connect = AsyncMock()
        mock_client.disconnect = AsyncMock()
        mock_client_class.return_value = mock_client

        with caplog.at_level("WARNING", logger="crewai.mcp.tool_resolver"):
            tools, _ = resolver._resolve_native(http_config)

        by_name = {tool.name.rsplit("_", 1)[-1]: tool for tool in tools}
        assert set(by_name) == {"good", "bad"}
        assert set(by_name["good"].args_schema.model_fields) == {"q"}
        assert by_name["bad"].args_schema.model_fields == {}
        assert _refused_schema_warning("bad") in caplog.text

    def test_url_path_keeps_other_tools_and_warns(self, resolver, caplog):
        tools = [
            MagicMock(name="good", inputSchema=_GOOD_SCHEMA, description="Good"),
            MagicMock(name="bad", inputSchema=_REFUSED_SCHEMA, description="Bad"),
        ]
        for tool, name in zip(tools, ("good", "bad"), strict=True):
            tool.name = name
        session = AsyncMock()
        session.list_tools = AsyncMock(return_value=MagicMock(tools=tools))
        session_cm = MagicMock()
        session_cm.__aenter__ = AsyncMock(return_value=session)
        session_cm.__aexit__ = AsyncMock(return_value=False)
        transport_cm = MagicMock()
        transport_cm.__aenter__ = AsyncMock(return_value=(None, None, None))
        transport_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "mcp.client.streamable_http.streamablehttp_client",
                return_value=transport_cm,
            ),
            patch("mcp.ClientSession", return_value=session_cm),
            caplog.at_level("WARNING", logger="crewai.mcp.tool_resolver"),
        ):
            schemas = asyncio.run(
                resolver._discover_mcp_tools("https://mcp.example.com/api")
            )

        assert set(schemas) == {"good", "bad"}
        assert set(schemas["good"]["args_schema"].model_fields) == {"q"}
        assert schemas["bad"]["args_schema"] is None
        assert _refused_schema_warning("bad") in caplog.text
