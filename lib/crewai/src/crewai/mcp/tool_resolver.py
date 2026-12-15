"""MCP tool resolution for CrewAI agents.

This module extracts all MCP-related tool resolution logic from the Agent class
into a standalone MCPToolResolver. It handles three flavours of MCP reference:

  1. Native configs:   MCPServerStdio / MCPServerHTTP / MCPServerSSE objects.
  2. HTTPS URLs:       e.g. "https://mcp.example.com/api"
  3. AMP references:   e.g. "notion" or "notion#search" (legacy "crewai-amp:" prefix also works)
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import sys
import time
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlparse


if sys.version_info >= (3, 11):
    from builtins import BaseExceptionGroup
else:
    from exceptiongroup import BaseExceptionGroup

from crewai.mcp.client import MCPClient
from crewai.mcp.config import (
    MCPServerConfig,
    MCPServerHTTP,
    MCPServerSSE,
    MCPServerStdio,
)
from crewai.mcp.exceptions import (
    MCPConnectionError,
    error_for_status,
    find_http_status,
    raise_connection_failure,
)
from crewai.mcp.filters import apply_mcp_filter
from crewai.mcp.transports.http import HTTPTransport
from crewai.mcp.transports.sse import SSETransport
from crewai.mcp.transports.stdio import StdioTransport
from crewai.utilities.string_utils import sanitize_tool_name


if TYPE_CHECKING:
    from crewai.tools.base_tool import BaseTool
    from crewai.utilities.logger import Logger

logger = logging.getLogger(__name__)

MCP_CONNECTION_TIMEOUT: Final[int] = 10
MCP_TOOL_EXECUTION_TIMEOUT: Final[int] = 30
MCP_DISCOVERY_TIMEOUT: Final[int] = 15
MCP_MAX_RETRIES: Final[int] = 3

_mcp_schema_cache: dict[str, Any] = {}
_cache_ttl: Final[int] = 300  # 5 minutes


class MCPToolResolver:
    """Resolves MCP server references / configs into CrewAI ``BaseTool`` instances.

    Typical lifecycle::

        resolver = MCPToolResolver(agent=my_agent, logger=my_agent._logger)
        tools = resolver.resolve(my_agent.mcps)
        # … agent executes tasks using *tools* …
        resolver.cleanup()

    The resolver owns the MCP client connections it creates and is responsible
    for tearing them down via :meth:`cleanup`.
    """

    def __init__(self, agent: Any, logger: Logger) -> None:
        self._agent = agent
        self._logger = logger
        self._clients: list[Any] = []

    @property
    def clients(self) -> list[Any]:
        return list(self._clients)

    def resolve(self, mcps: list[str | MCPServerConfig]) -> list[BaseTool]:
        """Convert MCP server references/configs to CrewAI tools."""
        all_tools: list[BaseTool] = []
        amp_refs: list[tuple[str, str | None]] = []

        for mcp_config in mcps:
            if isinstance(mcp_config, str) and mcp_config.startswith("https://"):
                all_tools.extend(self._resolve_external(mcp_config))
            elif isinstance(mcp_config, str):
                amp_refs.append(self._parse_amp_ref(mcp_config))
            else:
                tools, clients = self._resolve_native(mcp_config)
                all_tools.extend(tools)
                self._clients.extend(clients)

        if amp_refs:
            tools, clients = self._resolve_amp(amp_refs)
            all_tools.extend(tools)
            self._clients.extend(clients)

        return all_tools

    def cleanup(self) -> None:
        """Disconnect all MCP client connections."""
        if not self._clients:
            return

        async def _disconnect_all() -> None:
            for client in self._clients:
                if client and hasattr(client, "connected") and client.connected:
                    await client.disconnect()

        try:
            asyncio.run(_disconnect_all())
        except Exception as e:
            self._logger.log("error", f"Error during MCP client cleanup: {e}")
        finally:
            self._clients.clear()

    @staticmethod
    def _parse_amp_ref(mcp_config: str) -> tuple[str, str | None]:
        """Parse an AMP reference into *(slug, optional tool name)*.

        Accepts both bare slugs (``"notion"``, ``"notion#search"``) and the
        legacy ``"crewai-amp:notion"`` form.
        """
        bare = mcp_config.removeprefix("crewai-amp:")
        slug, _, specific_tool = bare.partition("#")
        return slug, specific_tool or None

    def _resolve_amp(
        self, amp_refs: list[tuple[str, str | None]]
    ) -> tuple[list[BaseTool], list[Any]]:
        """Fetch AMP configs in bulk and return their tools and clients.

        Resolves each unique slug only once (single connection per server),
        then applies per-ref tool filters to select specific tools.
        """
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.mcp_events import MCPConfigFetchFailedEvent

        unique_slugs = list(dict.fromkeys(slug for slug, _ in amp_refs))
        amp_configs_map = self._fetch_amp_mcp_configs(unique_slugs)

        all_tools: list[BaseTool] = []
        all_clients: list[Any] = []

        resolved_cache: dict[str, tuple[list[BaseTool], list[Any]]] = {}

        for slug in unique_slugs:
            config_dict = amp_configs_map.get(slug)
            if not config_dict:
                crewai_event_bus.emit(
                    self,
                    MCPConfigFetchFailedEvent(
                        slug=slug,
                        error=f"Config for '{slug}' not found. Make sure it is connected in your account.",
                        error_type="not_connected",
                    ),
                )
                continue

            mcp_server_config = self._build_mcp_config_from_dict(config_dict)

            try:
                tools, clients = self._resolve_native(
                    mcp_server_config, server_reference=slug
                )
                resolved_cache[slug] = (tools, clients)
                all_clients.extend(clients)
            except Exception as e:
                crewai_event_bus.emit(
                    self,
                    MCPConfigFetchFailedEvent(
                        slug=slug,
                        error=str(e),
                        error_type="connection_failed",
                    ),
                )

        for slug, specific_tool in amp_refs:
            cached = resolved_cache.get(slug)
            if not cached:
                continue

            slug_tools, _ = cached
            if specific_tool:
                sanitized = sanitize_tool_name(specific_tool)
                all_tools.extend(
                    t for t in slug_tools if t.name.endswith(f"_{sanitized}")
                )
            else:
                all_tools.extend(slug_tools)

        return all_tools, all_clients

    def _fetch_amp_mcp_configs(self, slugs: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch MCP server configurations via CrewAI+ API.

        Sends a GET request to the CrewAI+ mcps/configs endpoint with
        comma-separated slugs. CrewAI+ proxies the request to crewai-oauth.

        API-level failures return ``{}``; individual slugs will then
        surface as ``MCPConfigFetchFailedEvent`` in :meth:`_resolve_amp`.
        """
        import httpx

        try:
            from crewai_tools.tools.crewai_platform_tools.misc import (
                get_platform_integration_token,
            )

            from crewai.plus_api import PlusAPI

            plus_api = PlusAPI(api_key=get_platform_integration_token())
            response = plus_api.get_mcp_configs(slugs)
            if response.status_code == 200:
                configs: dict[str, dict[str, Any]] = response.json().get("configs", {})
                return configs

            self._logger.log(
                "debug",
                f"Failed to fetch MCP configs: HTTP {response.status_code}",
            )
            return {}

        except httpx.HTTPError as e:
            self._logger.log("debug", f"Failed to fetch MCP configs: {e}")
            return {}
        except Exception as e:
            self._logger.log("debug", f"Cannot fetch AMP MCP configs: {e}")
            return {}

    def _resolve_external(self, mcp_ref: str) -> list[BaseTool]:
        """Resolve an HTTPS MCP server URL into tools."""
        from crewai.tools.base_tool import BaseTool
        from crewai.tools.mcp_tool_wrapper import MCPToolWrapper

        if "#" in mcp_ref:
            server_url, specific_tool = mcp_ref.split("#", 1)
        else:
            server_url, specific_tool = mcp_ref, None

        server_params = {"url": server_url}
        server_name = self._extract_server_name(server_url)
        sanitized_specific_tool = (
            sanitize_tool_name(specific_tool) if specific_tool else None
        )

        try:
            tool_schemas = self._get_mcp_tool_schemas(server_params)

            if not tool_schemas:
                self._logger.log(
                    "warning", f"No tools discovered from MCP server: {server_url}"
                )
                return []

            tools = []
            for tool_name, schema in tool_schemas.items():
                if sanitized_specific_tool and tool_name != sanitized_specific_tool:
                    continue

                try:
                    wrapper = MCPToolWrapper(
                        mcp_server_params=server_params,
                        tool_name=tool_name,
                        tool_schema=schema,
                        server_name=server_name,
                    )
                    tools.append(wrapper)
                except Exception as e:
                    self._logger.log(
                        "warning",
                        f"Failed to create MCP tool wrapper for {tool_name}: {e}",
                    )
                    continue

            if specific_tool and not tools:
                self._logger.log(
                    "warning",
                    f"Specific tool '{specific_tool}' not found on MCP server: {server_url}",
                )

            return cast(list[BaseTool], tools)

        except MCPConnectionError as e:
            self._logger.log(
                "warning", f"Failed to connect to MCP server {server_url}: {e}"
            )
            raise
        except Exception as e:
            self._logger.log(
                "warning", f"Failed to connect to MCP server {server_url}: {e}"
            )
            return []

    @staticmethod
    def _create_transport(
        mcp_config: MCPServerConfig,
    ) -> tuple[StdioTransport | HTTPTransport | SSETransport, str]:
        """Create a fresh transport instance from an MCP server config.

        Returns a ``(transport, server_name)`` tuple. Each call produces an
        independent transport so that parallel tool executions never share
        state.
        """
        transport: StdioTransport | HTTPTransport | SSETransport
        if isinstance(mcp_config, MCPServerStdio):
            transport = StdioTransport(
                command=mcp_config.command,
                args=mcp_config.args,
                env=mcp_config.env,
            )
            server_name = MCPToolResolver._ensure_letter_prefix(
                f"{mcp_config.command}_{'_'.join(mcp_config.args)}"
            )
        elif isinstance(mcp_config, MCPServerHTTP):
            transport = HTTPTransport(
                url=mcp_config.url,
                headers=mcp_config.headers,
                streamable=mcp_config.streamable,
                auth=mcp_config.auth,
            )
            server_name = MCPToolResolver._extract_server_name(mcp_config.url)
        elif isinstance(mcp_config, MCPServerSSE):
            transport = SSETransport(
                url=mcp_config.url,
                headers=mcp_config.headers,
            )
            server_name = MCPToolResolver._extract_server_name(mcp_config.url)
        else:
            raise ValueError(f"Unsupported MCP server config type: {type(mcp_config)}")
        return transport, server_name

    def _resolve_native(
        self, mcp_config: MCPServerConfig, server_reference: str | None = None
    ) -> tuple[list[BaseTool], list[Any]]:
        """Resolve an ``MCPServerConfig`` into tools.

        Returns ``(tools, clients)`` where *clients* is always empty for
        native tools (clients are now created on-demand per invocation).
        A ``client_factory`` closure is passed to each ``MCPNativeTool`` so
        every call -- even concurrent calls to the *same* tool -- gets its
        own ``MCPClient`` + transport with no shared mutable state.

        *server_reference* is the AMP slug the server was requested by, when
        there is one; the tool name is derived from the URL and cannot be
        traced back to it.
        """
        from crewai.tools.base_tool import BaseTool, _never_cache_function
        from crewai.tools.mcp_native_tool import (
            MCPNativeListResourcesTool,
            MCPNativeReadResourceTool,
            MCPNativeTool,
        )

        discovery_transport, server_name = self._create_transport(mcp_config)
        discovery_client = MCPClient(
            transport=discovery_transport,
            cache_tools_list=mcp_config.cache_tools_list,
        )

        async def _setup_client_and_list_tools() -> tuple[
            list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
        ]:
            try:
                if not discovery_client.connected:
                    await discovery_client.connect()

                tools_list = await discovery_client.list_tools()
                resources_list: list[dict[str, Any]] = []
                templates_list: list[dict[str, Any]] = []
                if mcp_config.include_resources:
                    resources_list = await discovery_client.list_resources()
                    templates_list = await discovery_client.list_resource_templates()

                try:
                    await discovery_client.disconnect()
                    await asyncio.sleep(0.1)
                except Exception as e:
                    self._logger.log("error", f"Error during disconnect: {e}")

                return tools_list, resources_list, templates_list
            except (asyncio.CancelledError, Exception) as e:
                if discovery_client.connected:
                    try:
                        await discovery_client.disconnect()
                        await asyncio.sleep(0.1)
                    except Exception as disconnect_error:
                        if isinstance(disconnect_error, MCPConnectionError):
                            raise disconnect_error from e
                        self._logger.log(
                            "error", f"Error during disconnect: {disconnect_error}"
                        )
                if isinstance(e, MCPConnectionError):
                    raise
                if isinstance(e, asyncio.CancelledError):
                    raise_connection_failure(
                        f"Error during setup client and list tools: {e}", e
                    )
                raise RuntimeError(
                    f"Error during setup client and list tools: {e}"
                ) from e

        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                running_loop = False
            else:
                running_loop = True

            if running_loop:
                import concurrent.futures

                ctx = contextvars.copy_context()
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        ctx.run, asyncio.run, _setup_client_and_list_tools()
                    )
                    try:
                        tools_list, resources_list, templates_list = future.result()
                    except (asyncio.CancelledError, Exception) as e:
                        raise_connection_failure(
                            f"Failed to get native MCP tools: {e}", e
                        )
            else:
                try:
                    tools_list, resources_list, templates_list = asyncio.run(
                        _setup_client_and_list_tools()
                    )
                except (asyncio.CancelledError, Exception) as e:
                    raise_connection_failure(f"Failed to get native MCP tools: {e}", e)

            if mcp_config.tool_filter:
                tools_list = [
                    tool
                    for tool in tools_list
                    if apply_mcp_filter(
                        mcp_config.tool_filter, tool, self._agent, server_name
                    )
                ]

            if mcp_config.include_resources and mcp_config.resource_filter:
                resources_list = [
                    res
                    for res in resources_list
                    if apply_mcp_filter(
                        mcp_config.resource_filter, res, self._agent, server_name
                    )
                ]
                templates_list = [
                    tmpl
                    for tmpl in templates_list
                    if apply_mcp_filter(
                        mcp_config.resource_filter, tmpl, self._agent, server_name
                    )
                ]

            has_resources = bool(
                mcp_config.include_resources and (resources_list or templates_list)
            )
            if not tools_list and not has_resources:
                self._logger.log(
                    "warning",
                    f"No tools discovered from MCP server: {server_name}",
                )
                return cast(list[BaseTool], []), []

            def _client_factory() -> MCPClient:
                transport, _ = self._create_transport(mcp_config)
                return MCPClient(
                    transport=transport,
                    cache_tools_list=mcp_config.cache_tools_list,
                )

            tools: list[BaseTool] = []
            for tool_def in tools_list:
                tool_name = tool_def.get("name", "")
                original_tool_name = tool_def.get("original_name", tool_name)
                if not tool_name:
                    continue

                args_schema = None
                if tool_def.get("inputSchema"):
                    args_schema = self._json_schema_to_pydantic(
                        tool_name, tool_def["inputSchema"]
                    )

                tool_schema = {
                    "description": tool_def.get("description", ""),
                    "args_schema": args_schema,
                }

                try:
                    native_tool = MCPNativeTool(
                        client_factory=_client_factory,
                        tool_name=tool_name,
                        tool_schema=tool_schema,
                        server_name=server_name,
                        original_tool_name=original_tool_name,
                        server_reference=server_reference,
                    )
                    if getattr(mcp_config, "auth", None) is not None:
                        # A signed result belongs to its caller, like a signed tool list.
                        native_tool.cache_function = _never_cache_function
                    tools.append(native_tool)
                except Exception as e:
                    self._logger.log("error", f"Failed to create native MCP tool: {e}")
                    continue

            if has_resources:
                read_description = self._format_resource_tool_description(
                    server_name, resources_list, templates_list
                )
                resource_tools: list[BaseTool] = [
                    MCPNativeListResourcesTool(
                        client_factory=_client_factory,
                        server_name=server_name,
                        resource_filter=mcp_config.resource_filter,
                        agent=self._agent,
                    ),
                    MCPNativeReadResourceTool(
                        client_factory=_client_factory,
                        server_name=server_name,
                        description=read_description,
                        resource_filter=mcp_config.resource_filter,
                        agent=self._agent,
                    ),
                ]
                if getattr(mcp_config, "auth", None) is not None:
                    for resource_tool in resource_tools:
                        resource_tool.cache_function = _never_cache_function
                tools.extend(resource_tools)

            return tools, []
        except (MCPConnectionError, ConnectionError):
            raise
        except Exception as e:
            if discovery_client.connected:
                asyncio.run(discovery_client.disconnect())

            raise_connection_failure(f"Failed to get native MCP tools: {e}", e)

    @staticmethod
    def _format_resource_tool_description(
        server_name: str,
        resources: list[dict[str, Any]],
        templates: list[dict[str, Any]],
        max_entries: int = 25,
    ) -> str:
        """Build a concise prompt-safe description of available MCP resources."""
        lines = [f"Read an MCP resource by URI from {server_name}."]
        if resources:
            lines.append("Available resources:")
            for res in resources[:max_entries]:
                desc = f" - {res['description']}" if res.get("description") else ""
                lines.append(f"  * {res['uri']}{desc}")
            if len(resources) > max_entries:
                lines.append(
                    f"  ... ({len(resources) - max_entries} more; call {server_name}_list_mcp_resources)"
                )
        if templates:
            lines.append("Available URI templates:")
            for tmpl in templates[:max_entries]:
                desc = f" - {tmpl['description']}" if tmpl.get("description") else ""
                lines.append(f"  * {tmpl['uriTemplate']}{desc}")
            if len(templates) > max_entries:
                lines.append(
                    f"  ... ({len(templates) - max_entries} more; call {server_name}_list_mcp_resources)"
                )
        return "\n".join(lines)

    @staticmethod
    def _build_mcp_config_from_dict(
        config_dict: dict[str, Any],
    ) -> MCPServerConfig:
        """Convert a config dict from crewai-oauth into an MCPServerConfig."""
        config_type = config_dict.get("type", "http")
        include_resources = bool(config_dict.get("include_resources", False))

        if config_type == "sse":
            return MCPServerSSE(
                url=config_dict["url"],
                headers=config_dict.get("headers"),
                cache_tools_list=config_dict.get("cache_tools_list", False),
                include_resources=include_resources,
            )

        return MCPServerHTTP(
            url=config_dict["url"],
            headers=config_dict.get("headers"),
            streamable=config_dict.get("streamable", True),
            cache_tools_list=config_dict.get("cache_tools_list", False),
            include_resources=include_resources,
        )

    @staticmethod
    def _extract_server_name(server_url: str) -> str:
        """Extract clean server name from URL for tool prefixing."""
        parsed = urlparse(server_url)
        # Drop "user:pass@" so URL credentials stay out of tool names.
        domain = parsed.netloc.rpartition("@")[2].replace(".", "_")
        path = parsed.path.replace("/", "_").strip("_")
        name = f"{domain}_{path}" if path else domain
        return MCPToolResolver._ensure_letter_prefix(name)

    @staticmethod
    def _ensure_letter_prefix(server_name: str) -> str:
        """Prefix ``mcp_`` when the sanitized server name doesn't start with a letter.

        Provider function names must start with a letter, so a server name such
        as an IP address would make every tool from that server invalid.
        """
        if sanitize_tool_name(server_name)[:1].isalpha():
            return server_name
        return f"mcp_{server_name}"

    def _get_mcp_tool_schemas(
        self, server_params: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """Get tool schemas from MCP server with caching."""
        server_url = server_params["url"]

        cache_key = server_url
        current_time = time.time()

        if cache_key in _mcp_schema_cache:
            cached_data, cache_time = _mcp_schema_cache[cache_key]
            if current_time - cache_time < _cache_ttl:
                self._logger.log(
                    "debug", f"Using cached MCP tool schemas for {server_url}"
                )
                return cached_data  # type: ignore[no-any-return]

        try:
            schemas = asyncio.run(self._get_mcp_tool_schemas_async(server_params))
            _mcp_schema_cache[cache_key] = (schemas, current_time)
            return schemas
        except MCPConnectionError:
            raise
        except Exception as e:
            self._logger.log(
                "warning", f"Failed to get MCP tool schemas from {server_url}: {e}"
            )
            return {}

    async def _get_mcp_tool_schemas_async(
        self, server_params: dict[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """Async implementation of MCP tool schema retrieval."""
        server_url = server_params["url"]
        return await self._retry_mcp_discovery(
            self._discover_mcp_tools_with_timeout, server_url
        )

    async def _retry_mcp_discovery(
        self, operation_func: Any, server_url: str
    ) -> dict[str, dict[str, Any]]:
        """Retry MCP discovery with exponential backoff."""
        last_error = None

        for attempt in range(MCP_MAX_RETRIES):
            result, error, should_retry = await self._attempt_mcp_discovery(
                operation_func, server_url
            )

            if result is not None:
                return result

            if not should_retry:
                raise RuntimeError(error)

            last_error = error
            if attempt < MCP_MAX_RETRIES - 1:
                wait_time = 2**attempt
                await asyncio.sleep(wait_time)

        raise RuntimeError(
            f"Failed to discover MCP tools after {MCP_MAX_RETRIES} attempts: {last_error}"
        )

    @staticmethod
    async def _attempt_mcp_discovery(
        operation_func: Any, server_url: str
    ) -> tuple[dict[str, dict[str, Any]] | None, str, bool]:
        """Attempt single MCP discovery; returns *(result, error_message, should_retry)*."""
        try:
            result = await operation_func(server_url)
            return result, "", False

        except ImportError:
            return (
                None,
                "MCP library not available. Please install with: pip install mcp",
                False,
            )

        except asyncio.TimeoutError:
            return (
                None,
                f"MCP discovery timed out after {MCP_DISCOVERY_TIMEOUT} seconds",
                True,
            )

        except (Exception, BaseExceptionGroup) as e:
            status_code = find_http_status(e)
            if status_code is not None:
                raise error_for_status(status_code, detail=str(e)) from e
            if isinstance(e, MCPConnectionError):
                raise

            error_str = str(e).lower()

            if "connection" in error_str or "network" in error_str:
                return None, f"Network connection failed: {e!s}", True
            if "json" in error_str or "parsing" in error_str:
                return None, f"Server response parsing error: {e!s}", True
            return None, f"MCP discovery error: {e!s}", False

    async def _discover_mcp_tools_with_timeout(
        self, server_url: str
    ) -> dict[str, dict[str, Any]]:
        """Discover MCP tools with timeout wrapper."""
        return await asyncio.wait_for(
            self._discover_mcp_tools(server_url), timeout=MCP_DISCOVERY_TIMEOUT
        )

    async def _discover_mcp_tools(self, server_url: str) -> dict[str, dict[str, Any]]:
        """Discover tools from an MCP server (HTTPS / streamable-HTTP path)."""
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        from crewai.utilities.string_utils import sanitize_tool_name

        async with streamablehttp_client(server_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(
                    session.initialize(), timeout=MCP_CONNECTION_TIMEOUT
                )

                tools_result = await asyncio.wait_for(
                    session.list_tools(),
                    timeout=MCP_DISCOVERY_TIMEOUT - MCP_CONNECTION_TIMEOUT,
                )

                schemas = {}
                for tool in tools_result.tools:
                    args_schema = None
                    if hasattr(tool, "inputSchema") and tool.inputSchema:
                        args_schema = self._json_schema_to_pydantic(
                            sanitize_tool_name(tool.name), tool.inputSchema
                        )

                    schemas[sanitize_tool_name(tool.name)] = {
                        "description": getattr(tool, "description", ""),
                        "args_schema": args_schema,
                    }
                return schemas

    @staticmethod
    def _json_schema_to_pydantic(
        tool_name: str, json_schema: dict[str, Any]
    ) -> type | None:
        """Convert JSON Schema to a Pydantic model for tool arguments.

        Returns None, with a warning, when the schema can't be used.
        """
        from crewai.utilities.pydantic_schema_utils import create_model_from_schema

        model_name = f"{tool_name.replace('-', '_').replace(' ', '_')}Schema"
        try:
            return create_model_from_schema(
                json_schema,
                model_name=model_name,
                enrich_descriptions=True,
            )
        except Exception as e:
            logger.warning(
                "MCP tool %s: could not build its argument schema (%s). The tool "
                "runs without one; its arguments are not described to the model "
                "or validated.",
                tool_name,
                e,
            )
            return None
