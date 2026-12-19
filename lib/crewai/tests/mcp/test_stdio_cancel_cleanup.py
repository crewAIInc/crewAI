"""Cancellation must wait for SDK teardown in the task that entered it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

import anyio
from crewai.mcp.client import MCPClient
from crewai.mcp.transports.stdio import StdioTransport
import pytest


@pytest.mark.asyncio
async def test_repeated_task_cancel_waits_for_sdk_context_exit() -> None:
    entered: list[asyncio.Task[Any] | None] = []
    exited: list[asyncio.Task[Any] | None] = []
    closing = asyncio.Event()
    release = asyncio.Event()

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        async with anyio.create_task_group():
            entered.append(asyncio.current_task())
            try:
                yield object(), object()
            finally:
                closing.set()
                await release.wait()
                exited.append(asyncio.current_task())

    transport = StdioTransport("synthetic")
    with patch("mcp.client.stdio.stdio_client", sdk_context):
        await transport.connect()
        task = asyncio.create_task(transport.disconnect())
        await closing.wait()
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
        assert transport.connected
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert entered == exited
        assert not transport.connected
        await transport.disconnect()


@pytest.mark.asyncio
async def test_anyio_cancel_scope_waits_for_cleanup_without_scope_stack_errors() -> (
    None
):
    exited = asyncio.Event()

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        async with anyio.create_task_group():
            try:
                yield object(), object()
            finally:
                await asyncio.sleep(0.01)
                exited.set()

    transport = StdioTransport("synthetic")
    with patch("mcp.client.stdio.stdio_client", sdk_context):
        await transport.connect()
        with anyio.CancelScope() as scope:
            scope.cancel()
            await transport.disconnect()
            assert exited.is_set()
            await anyio.lowlevel.checkpoint()
        assert scope.cancelled_caught
        assert not transport.connected


@pytest.mark.asyncio
async def test_cancellation_during_stalled_startup_waits_for_cleanup() -> None:
    started = asyncio.Event()
    closing = asyncio.Event()
    release_cleanup = asyncio.Event()
    exited = asyncio.Event()

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        async with anyio.create_task_group():
            try:
                started.set()
                await asyncio.Event().wait()
                yield object(), object()
            finally:
                closing.set()
                await release_cleanup.wait()
                exited.set()

    transport = StdioTransport("synthetic")
    with patch("mcp.client.stdio.stdio_client", sdk_context):
        task = asyncio.create_task(transport.connect())
        await started.wait()
        task.cancel()
        await closing.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert exited.is_set()
        assert not transport.connected
        await transport.disconnect()


@pytest.mark.asyncio
async def test_failed_startup_allows_retry() -> None:
    attempts = 0

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("synthetic startup failure")
        async with anyio.create_task_group():
            yield object(), object()

    transport = StdioTransport("synthetic")
    with patch("mcp.client.stdio.stdio_client", sdk_context):
        with pytest.raises(ConnectionError, match="synthetic startup failure"):
            await transport.connect()
        assert not transport.connected
        await transport.connect()
        assert transport.connected
        await transport.disconnect()
        assert not transport.connected


@pytest.mark.asyncio
async def test_failed_teardown_allows_reconnect(
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts = 0

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        nonlocal attempts
        attempts += 1
        yield object(), object()
        if attempts == 1:
            raise OSError("synthetic teardown failure")

    transport = StdioTransport("synthetic")
    with patch("mcp.client.stdio.stdio_client", sdk_context):
        await transport.connect()
        await transport.disconnect()
        assert not transport.connected
        assert "synthetic teardown failure" in caplog.text
        await transport.disconnect()
        await transport.connect()
        assert transport.connected
        await transport.disconnect()
        assert not transport.connected


@pytest.mark.asyncio
async def test_client_cancellation_during_session_exit_still_closes_transport() -> None:
    session_closing = asyncio.Event()
    transport_closing = asyncio.Event()
    release_transport = asyncio.Event()
    exited = asyncio.Event()

    class Session:
        async def initialize(self) -> None:
            pass

        async def __aenter__(self) -> Session:
            self.context = anyio.create_task_group()
            await self.context.__aenter__()
            return self

        async def __aexit__(self, *exc: Any) -> None:
            try:
                session_closing.set()
                await asyncio.Event().wait()
            finally:
                await self.context.__aexit__(*exc)

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        async with anyio.create_task_group():
            try:
                yield object(), object()
            finally:
                transport_closing.set()
                await release_transport.wait()
                exited.set()

    transport = StdioTransport("synthetic")
    client = MCPClient(transport)

    async def lifecycle() -> None:
        await client.connect()
        await client.disconnect()

    with (
        patch("mcp.client.stdio.stdio_client", sdk_context),
        patch("mcp.ClientSession", return_value=Session()),
    ):
        task = asyncio.create_task(lifecycle())
        await session_closing.wait()
        task.cancel()
        await transport_closing.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release_transport.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert exited.is_set()
        assert not client.connected
        assert not transport.connected
        await client.disconnect()


@pytest.mark.asyncio
async def test_cancellation_is_preserved_when_teardown_also_fails() -> None:
    closing = asyncio.Event()
    release = asyncio.Event()

    @asynccontextmanager
    async def sdk_context(_: object) -> AsyncIterator[tuple[object, object]]:
        yield object(), object()
        closing.set()
        await release.wait()
        raise OSError("synthetic teardown failure after cancellation")

    transport = StdioTransport("synthetic")
    with patch("mcp.client.stdio.stdio_client", sdk_context):
        await transport.connect()
        task = asyncio.create_task(transport.disconnect())
        await closing.wait()
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not transport.connected
        await transport.disconnect()
