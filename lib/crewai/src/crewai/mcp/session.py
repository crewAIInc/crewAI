"""A Model Context Protocol client session over a CrewAI transport."""

from __future__ import annotations

import asyncio
import logging
from types import TracebackType
from typing import Any, TypeVar

from crewai_core.version import get_crewai_version
import httpx
from pydantic import BaseModel
from typing_extensions import Self

from crewai.mcp.exceptions import MCPConnectionError
from crewai.mcp.transports.base import BaseTransport
from crewai.mcp.types import (
    LATEST_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    CallToolResult,
    GetPromptResult,
    InitializeResult,
    JSONRPCError,
    JSONRPCMessage,
    ListPromptsResult,
    ListResourceTemplatesResult,
    ListResourcesResult,
    ListToolsResult,
    Prompt,
    ReadResourceResult,
    Resource,
    ResourceTemplate,
    Tool,
)


logger = logging.getLogger(__name__)

_METHOD_NOT_FOUND = -32601
_MAX_LIST_PAGES = 100
_PageT = TypeVar("_PageT", bound=BaseModel)


class MCPServerError(Exception):
    """A JSON-RPC error a server answered a request with."""

    def __init__(self, code: int, message: str) -> None:
        """Create an MCPServerError.

        Args:
            code: The JSON-RPC error code.
            message: The server's error message.
        """
        super().__init__(message)
        self.code = code


class MCPSession:
    """Sends requests over a connected transport and matches the answers to them.

    CrewAI declares no client capabilities, so a server has nothing to ask of
    it beyond ``ping``. Any other request a server sends is answered with
    "method not found", and notifications are dropped.

    Example:
        ```python
        async with HTTPTransport(url="https://example.com/mcp") as transport:
            async with MCPSession(transport) as session:
                await session.initialize()
                tools = await session.list_tools()
        ```
    """

    def __init__(self, transport: BaseTransport) -> None:
        """Create a session.

        Args:
            transport: A connected transport.
        """
        self._transport = transport
        self._pending: dict[int | str, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = 0
        self._reader: asyncio.Task[None] | None = None
        self._failure: Exception | None = None
        self.server_capabilities: dict[str, Any] | None = None

    async def __aenter__(self) -> Self:
        """Start reading the transport's incoming messages."""
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop reading the transport's incoming messages."""
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if self._failure is None:
            self._fail(MCPConnectionError("The MCP session is closed."))

    def _fail(self, error: Exception) -> None:
        """Fail every request still waiting, and every later one, with *error*."""
        self._failure = error
        for waiting in self._pending.values():
            if not waiting.done():
                waiting.set_exception(error)

    async def _read(self) -> None:
        while True:
            try:
                message = await self._transport.receive()
            except Exception as error:
                # receive() raises what ended the connection.
                self._fail(error)
                return
            if message.method is not None:
                if message.id is not None:
                    await self._answer(message.id, message.method)
                continue
            if message.id is None:
                continue
            waiting = self._pending.get(message.id)
            if waiting is None or waiting.done():
                continue
            if message.error is not None:
                waiting.set_exception(
                    MCPServerError(message.error.code, message.error.message)
                )
            else:
                waiting.set_result(message.result or {})

    async def _answer(self, request_id: int | str, method: str) -> None:
        reply = JSONRPCMessage(id=request_id)
        if method == "ping":
            reply.result = {}
        else:
            reply.error = JSONRPCError(
                code=_METHOD_NOT_FOUND, message=f"Method not found: {method}"
            )
        try:
            await self._transport.send(reply)
        except (httpx.HTTPError, OSError) as error:
            # The server asked; if the reply cannot be delivered the requests
            # CrewAI makes itself will report the broken connection.
            logger.debug(
                "Could not answer the MCP server's %s request: %s", method, error
            )

    async def _request(
        self, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if self._failure is not None:
            raise self._failure
        request_id = self._next_id
        self._next_id += 1
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[request_id] = future
        try:
            await self._transport.send(
                JSONRPCMessage(id=request_id, method=method, params=params)
            )
            return await future
        finally:
            del self._pending[request_id]
            if future.done() and not future.cancelled():
                # Mark the outcome as seen: send() may have raised first.
                future.exception()

    async def initialize(self) -> InitializeResult:
        """Run the handshake every other request depends on.

        Returns:
            The server's answer.

        Raises:
            RuntimeError: If the server chose a protocol version CrewAI does
                not speak.
        """
        result = InitializeResult.model_validate(
            await self._request(
                "initialize",
                {
                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "crewai", "version": get_crewai_version()},
                },
            )
        )
        if result.protocolVersion not in SUPPORTED_PROTOCOL_VERSIONS:
            raise RuntimeError(
                f"Unsupported protocol version from the server: {result.protocolVersion}"
            )
        self._transport.protocol_version = result.protocolVersion
        self.server_capabilities = result.capabilities
        await self._transport.send(JSONRPCMessage(method="notifications/initialized"))
        return result

    async def _list_paginated(
        self,
        method: str,
        result_model: type[_PageT],
        items_attr: str,
    ) -> list[Any]:
        """Collect all pages for an MCP cursor-paginated listing RPC."""
        items: list[Any] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(_MAX_LIST_PAGES):
            page = result_model.model_validate(
                await self._request(method, {"cursor": cursor} if cursor else None)
            )
            items.extend(getattr(page, items_attr))
            next_cursor = getattr(page, "nextCursor", None)
            if not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return items

    async def list_tools(self) -> list[Tool]:
        """List the server's tools, following every page.

        Returns:
            The tools.
        """
        return await self._list_paginated("tools/list", ListToolsResult, "tools")

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> CallToolResult:
        """Call a tool.

        Args:
            name: The tool's name on the server.
            arguments: The tool's arguments.

        Returns:
            The tool's result. A tool that failed answers with ``isError`` set.
        """
        params: dict[str, Any] = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        return CallToolResult.model_validate(await self._request("tools/call", params))

    async def list_prompts(self) -> list[Prompt]:
        """List the server's prompts, following every page.

        Returns:
            The prompts.
        """
        return await self._list_paginated("prompts/list", ListPromptsResult, "prompts")

    async def get_prompt(
        self, name: str, arguments: dict[str, str] | None = None
    ) -> GetPromptResult:
        """Render a prompt.

        Args:
            name: The prompt's name on the server.
            arguments: The prompt's arguments.

        Returns:
            The rendered prompt.
        """
        params: dict[str, Any] = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        return GetPromptResult.model_validate(
            await self._request("prompts/get", params)
        )

    async def list_resources(self) -> list[Resource]:
        """List the server's resources, following every page.

        Returns:
            The resources.
        """
        return await self._list_paginated(
            "resources/list", ListResourcesResult, "resources"
        )

    async def list_resource_templates(self) -> list[ResourceTemplate]:
        """List the server's URI resource templates, following every page.

        Returns:
            The resource templates.
        """
        return await self._list_paginated(
            "resources/templates/list",
            ListResourceTemplatesResult,
            "resourceTemplates",
        )

    async def read_resource(self, uri: str) -> ReadResourceResult:
        """Read an MCP resource by URI.

        Args:
            uri: The resource URI to read.

        Returns:
            The resource contents.
        """
        return ReadResourceResult.model_validate(
            await self._request("resources/read", {"uri": uri})
        )
