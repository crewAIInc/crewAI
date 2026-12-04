"""Tests for A2A task utilities."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from a2a.server.agent_execution import RequestContext
from a2a.server.events import EventQueue
from a2a.types import Message, Task as A2ATask, TaskState, TaskStatus

from crewai.a2a.utils.task import cancel, cancellable, execute


@pytest.fixture
def mock_agent() -> MagicMock:
    """Create a mock CrewAI agent."""
    agent = MagicMock()
    agent.role = "Test Agent"
    agent.tools = []
    agent.aexecute_task = AsyncMock(return_value="Task completed successfully")
    return agent


@pytest.fixture
def mock_task(mock_context: MagicMock) -> MagicMock:
    """Create a mock Task."""
    task = MagicMock()
    task.id = mock_context.task_id
    task.name = "Mock Task"
    task.description = "Mock task description"
    return task


@pytest.fixture
def mock_context() -> MagicMock:
    """Create a mock RequestContext."""
    context = MagicMock(spec=RequestContext)
    context.task_id = "test-task-123"
    context.context_id = "test-context-456"
    context.get_user_input.return_value = "Test user message"
    context.message = MagicMock(spec=Message)
    context.message.parts = []
    context.current_task = None
    return context


@pytest.fixture
def mock_event_queue() -> AsyncMock:
    """Create a mock EventQueue."""
    queue = AsyncMock(spec=EventQueue)
    queue.enqueue_event = AsyncMock()
    return queue


@pytest_asyncio.fixture(autouse=True)
async def clear_cache(mock_context: MagicMock) -> None:
    """Clear cancel flag from cache before each test."""
    from aiocache import caches

    cache = caches.get("default")
    await cache.delete(f"cancel:{mock_context.task_id}")


class TestCancellableDecorator:
    """Tests for the cancellable decorator."""

    @pytest.mark.asyncio
    async def test_executes_function_without_context(self) -> None:
        """Function executes normally when no RequestContext is provided."""
        call_count = 0

        @cancellable
        async def my_func(value: int) -> int:
            nonlocal call_count
            call_count += 1
            return value * 2

        result = await my_func(5)

        assert result == 10
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_executes_function_with_context(self, mock_context: MagicMock) -> None:
        """Function executes normally with RequestContext when not cancelled."""
        @cancellable
        async def my_func(context: RequestContext) -> str:
            await asyncio.sleep(0.01)
            return "completed"

        result = await my_func(mock_context)

        assert result == "completed"

    @pytest.mark.asyncio
    async def test_cancellation_raises_cancelled_error(
        self, mock_context: MagicMock
    ) -> None:
        """Function raises CancelledError when cancel flag is set."""
        from aiocache import caches

        cache = caches.get("default")

        @cancellable
        async def slow_func(context: RequestContext) -> str:
            await asyncio.sleep(1.0)
            return "should not reach"

        await cache.set(f"cancel:{mock_context.task_id}", True)

        with pytest.raises(asyncio.CancelledError):
            await slow_func(mock_context)

    @pytest.mark.asyncio
    async def test_cleanup_removes_cancel_flag(self, mock_context: MagicMock) -> None:
        """Cancel flag is cleaned up after execution."""
        from aiocache import caches

        cache = caches.get("default")

        @cancellable
        async def quick_func(context: RequestContext) -> str:
            return "done"

        await quick_func(mock_context)

        flag = await cache.get(f"cancel:{mock_context.task_id}")
        assert flag is None

    @pytest.mark.asyncio
    async def test_extracts_context_from_kwargs(self, mock_context: MagicMock) -> None:
        """Context can be passed as keyword argument."""
        @cancellable
        async def my_func(value: int, context: RequestContext | None = None) -> int:
            return value + 1

        result = await my_func(10, context=mock_context)

        assert result == 11


class TestExecute:
    """Tests for the execute function."""

    @pytest.mark.asyncio
    async def test_successful_execution(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
    ) -> None:
        """Execute completes successfully and enqueues completed task."""
        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task),
            patch("crewai.a2a.utils.task.crewai_event_bus") as mock_bus,
        ):
            await execute(mock_agent, mock_context, mock_event_queue)

        mock_agent.aexecute_task.assert_called_once()
        mock_event_queue.enqueue_event.assert_called_once()
        assert mock_bus.emit.call_count == 2

    @pytest.mark.asyncio
    async def test_emits_started_event(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
    ) -> None:
        """Execute emits A2AServerTaskStartedEvent."""
        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task),
            patch("crewai.a2a.utils.task.crewai_event_bus") as mock_bus,
        ):
            await execute(mock_agent, mock_context, mock_event_queue)

        first_call = mock_bus.emit.call_args_list[0]
        event = first_call[0][1]

        assert event.type == "a2a_server_task_started"
        assert event.task_id == mock_context.task_id
        assert event.context_id == mock_context.context_id

    @pytest.mark.asyncio
    async def test_emits_completed_event(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
    ) -> None:
        """Execute emits A2AServerTaskCompletedEvent on success."""
        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task),
            patch("crewai.a2a.utils.task.crewai_event_bus") as mock_bus,
        ):
            await execute(mock_agent, mock_context, mock_event_queue)

        second_call = mock_bus.emit.call_args_list[1]
        event = second_call[0][1]

        assert event.type == "a2a_server_task_completed"
        assert event.task_id == mock_context.task_id
        assert event.result == "Task completed successfully"

    @pytest.mark.asyncio
    async def test_emits_failed_event_on_exception(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
    ) -> None:
        """Execute emits A2AServerTaskFailedEvent on exception."""
        mock_agent.aexecute_task = AsyncMock(side_effect=ValueError("Test error"))

        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task),
            patch("crewai.a2a.utils.task.crewai_event_bus") as mock_bus,
        ):
            with pytest.raises(Exception):
                await execute(mock_agent, mock_context, mock_event_queue)

        failed_call = mock_bus.emit.call_args_list[1]
        event = failed_call[0][1]

        assert event.type == "a2a_server_task_failed"
        assert "Test error" in event.error

    @pytest.mark.asyncio
    async def test_emits_canceled_event_on_cancellation(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
    ) -> None:
        """Execute emits A2AServerTaskCanceledEvent on CancelledError."""
        mock_agent.aexecute_task = AsyncMock(side_effect=asyncio.CancelledError())

        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task),
            patch("crewai.a2a.utils.task.crewai_event_bus") as mock_bus,
        ):
            with pytest.raises(asyncio.CancelledError):
                await execute(mock_agent, mock_context, mock_event_queue)

        canceled_call = mock_bus.emit.call_args_list[1]
        event = canceled_call[0][1]

        assert event.type == "a2a_server_task_canceled"
        assert event.task_id == mock_context.task_id


class TestCancel:
    """Tests for the cancel function."""

    @pytest.mark.asyncio
    async def test_sets_cancel_flag_in_cache(
        self,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Cancel sets the cancel flag in cache."""
        from aiocache import caches

        cache = caches.get("default")

        await cancel(mock_context, mock_event_queue)

        flag = await cache.get(f"cancel:{mock_context.task_id}")
        assert flag is True

    @pytest.mark.asyncio
    async def test_enqueues_task_status_update_event(
        self,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Cancel enqueues TaskStatusUpdateEvent with canceled state."""
        await cancel(mock_context, mock_event_queue)

        mock_event_queue.enqueue_event.assert_called_once()
        event = mock_event_queue.enqueue_event.call_args[0][0]

        assert event.task_id == mock_context.task_id
        assert event.context_id == mock_context.context_id
        assert event.status.state == TaskState.canceled
        assert event.final is True

    @pytest.mark.asyncio
    async def test_returns_none_when_no_current_task(
        self,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Cancel returns None when context has no current_task."""
        mock_context.current_task = None

        result = await cancel(mock_context, mock_event_queue)

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_updated_task_when_current_task_exists(
        self,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Cancel returns updated task when context has current_task."""
        current_task = MagicMock(spec=A2ATask)
        current_task.status = TaskStatus(state=TaskState.working)
        mock_context.current_task = current_task

        result = await cancel(mock_context, mock_event_queue)

        assert result is current_task
        assert result.status.state == TaskState.canceled

    @pytest.mark.asyncio
    async def test_cleanup_after_cancel(
        self,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
    ) -> None:
        """Cancel flag persists for cancellable decorator to detect."""
        from aiocache import caches

        cache = caches.get("default")

        await cancel(mock_context, mock_event_queue)

        flag = await cache.get(f"cancel:{mock_context.task_id}")
        assert flag is True

        await cache.delete(f"cancel:{mock_context.task_id}")


class TestExecuteAndCancelIntegration:
    """Integration tests for execute and cancel working together."""

    @pytest.mark.asyncio
    async def test_cancel_stops_running_execute(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
    ) -> None:
        """Calling cancel stops a running execute."""
        async def slow_task(**kwargs: Any) -> str:
            await asyncio.sleep(2.0)
            return "should not complete"

        mock_agent.aexecute_task = slow_task

        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task),
            patch("crewai.a2a.utils.task.crewai_event_bus"),
        ):
            execute_task = asyncio.create_task(
                execute(mock_agent, mock_context, mock_event_queue)
            )

            await asyncio.sleep(0.1)
            await cancel(mock_context, mock_event_queue)

            with pytest.raises(asyncio.CancelledError):
                await execute_task

class TestRefusedResponseSchema:
    """A peer's response schema that crewAI refuses is skipped with a warning."""

    @pytest.mark.asyncio
    async def test_remote_ref_warns_and_runs_without_response_model(
        self,
        mock_agent: MagicMock,
        mock_context: MagicMock,
        mock_event_queue: AsyncMock,
        mock_task: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from a2a.types import Part, TextPart

        mock_agent.a2a = None
        mock_context.message.parts = [
            Part(
                root=TextPart(
                    text="hi",
                    metadata={
                        "schema": {
                            "type": "object",
                            "properties": {
                                "x": {"$ref": "http://169.254.169.254/latest"}
                            },
                        }
                    },
                )
            )
        ]

        with (
            patch("crewai.a2a.utils.task.Task", return_value=mock_task) as task_cls,
            patch("crewai.a2a.utils.task.crewai_event_bus"),
            caplog.at_level("WARNING", logger="crewai.a2a.utils.task"),
        ):
            await execute(mock_agent, mock_context, mock_event_queue)

        assert task_cls.call_args.kwargs["response_model"] is None
        assert (
            "Ignoring the response schema sent with this A2A request: JSON Schema "
            "$ref 'http://169.254.169.254/latest' points outside the schema; only "
            "local refs starting with '#' are allowed. The agent answers without "
            "a structured response format."
        ) in caplog.text


class TestValkeyExtraMissing:
    """When VALKEY_URL is set but the optional valkey extra is not installed,
    _ensure_task_cache must raise a clear, actionable ImportError instead of the
    bare glide ImportError leaking from every cancellable A2A task.
    """

    def test_missing_valkey_extra_raises_clear_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        import crewai.a2a.utils.task as task_mod

        monkeypatch.setenv("VALKEY_URL", "valkey://localhost:6379")
        # Reset the one-time init guard so _ensure_task_cache runs its body.
        monkeypatch.setattr(task_mod, "_cache_initialized", False)
        monkeypatch.setattr(task_mod, "_task_cache", None)

        real_import = builtins.__import__

        def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "crewai.memory.storage.valkey_cache" or name.endswith(
                "valkey_cache"
            ):
                raise ImportError("No module named 'glide'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked_import)

        with pytest.raises(ImportError, match=r"crewai\[valkey\]"):
            task_mod._ensure_task_cache()


class _FlakyValkeyCache:
    """Stand-in for ValkeyCache whose get() fails a set number of times."""

    def __init__(self, get_failures: int, then: Any = None, delete_error: bool = False):
        self.get_failures = get_failures
        self.then = then
        self.delete_error = delete_error
        self.get_calls = 0

    async def get(self, key: str) -> Any:
        self.get_calls += 1
        if self.get_calls <= self.get_failures:
            raise RuntimeError("Cannot connect to Valkey. Check connection settings.")
        return self.then

    async def delete(self, key: str) -> bool:
        if self.delete_error:
            raise RuntimeError("Cannot connect to Valkey. Check connection settings.")
        return True


class TestCancelWatcherErrors:
    """A Valkey error in the cancel watcher must never cancel a running task,
    and a failing flag cleanup must not replace the task's outcome.
    """

    @pytest.fixture
    def use_valkey(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        import crewai.a2a.utils.task as task_mod

        def _install(fake: _FlakyValkeyCache) -> _FlakyValkeyCache:
            monkeypatch.setattr(task_mod, "_cache_initialized", True)
            monkeypatch.setattr(task_mod, "_task_cache", fake)
            return fake

        return _install

    @pytest.mark.asyncio
    async def test_unreachable_valkey_does_not_cancel_task(
        self, mock_context: MagicMock, use_valkey: Any
    ) -> None:
        fake = use_valkey(_FlakyValkeyCache(get_failures=10_000))

        @cancellable
        async def work(context: RequestContext) -> str:
            await asyncio.sleep(0.35)  # spans several 100ms polls
            return "finished"

        assert await work(mock_context) == "finished"
        assert fake.get_calls >= 2  # it kept polling through the errors

    @pytest.mark.asyncio
    async def test_cancel_still_detected_after_transient_errors(
        self, mock_context: MagicMock, use_valkey: Any
    ) -> None:
        use_valkey(_FlakyValkeyCache(get_failures=2, then=True))

        @cancellable
        async def slow(context: RequestContext) -> str:
            await asyncio.sleep(5)
            return "should not reach"

        with pytest.raises(asyncio.CancelledError):
            await slow(mock_context)

    @pytest.mark.asyncio
    async def test_error_streak_logged_once(
        self, mock_context: MagicMock, use_valkey: Any
    ) -> None:
        import crewai.a2a.utils.task as task_mod

        use_valkey(_FlakyValkeyCache(get_failures=10_000))

        @cancellable
        async def work(context: RequestContext) -> str:
            await asyncio.sleep(0.35)
            return "finished"

        with patch.object(task_mod.logger, "warning") as warn:
            await work(mock_context)

        poll_warnings = [
            c for c in warn.call_args_list if "continuing to poll" in c.args[0]
        ]
        assert len(poll_warnings) == 1

    @pytest.mark.asyncio
    async def test_cleanup_error_does_not_replace_result(
        self, mock_context: MagicMock, use_valkey: Any
    ) -> None:
        use_valkey(_FlakyValkeyCache(get_failures=0, then=None, delete_error=True))

        @cancellable
        async def work(context: RequestContext) -> str:
            return "finished"

        assert await work(mock_context) == "finished"

    @pytest.mark.asyncio
    async def test_cleanup_error_does_not_mask_task_exception(
        self, mock_context: MagicMock, use_valkey: Any
    ) -> None:
        use_valkey(_FlakyValkeyCache(get_failures=0, then=None, delete_error=True))

        @cancellable
        async def work(context: RequestContext) -> str:
            raise ValueError("real failure")

        with pytest.raises(ValueError, match="real failure"):
            await work(mock_context)

    @pytest.mark.asyncio
    async def test_watcher_that_raises_is_not_a_cancel(
        self, mock_context: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # aiocache Redis path: a pub/sub error outside (OSError, ConnectionError)
        # escapes the watcher. The decorator must not read that as a cancel.
        import crewai.a2a.utils.task as task_mod

        redis_like = MagicMock()  # not a SimpleMemoryCache, so pub/sub is used
        redis_like.client.pubsub.side_effect = RuntimeError("pubsub unavailable")
        redis_like.delete = AsyncMock(return_value=True)
        fake_caches = MagicMock()
        fake_caches.get.return_value = redis_like
        monkeypatch.setattr(task_mod, "_cache_initialized", True)
        monkeypatch.setattr(task_mod, "_task_cache", None)
        monkeypatch.setattr(task_mod, "caches", fake_caches)

        @cancellable
        async def work(context: RequestContext) -> str:
            await asyncio.sleep(0.05)
            return "finished"

        assert await work(mock_context) == "finished"


class TestRedisCancelWatcherStaysArmed:
    """aiocache Redis path: if pub/sub fails or its stream ends, the watcher
    must fall back to polling so a later cancel() still stops the task.
    """

    @staticmethod
    def _install(
        monkeypatch: pytest.MonkeyPatch, redis_like: MagicMock
    ) -> None:
        import crewai.a2a.utils.task as task_mod

        redis_like.delete = AsyncMock(return_value=True)
        fake_caches = MagicMock()
        fake_caches.get.return_value = redis_like
        monkeypatch.setattr(task_mod, "_cache_initialized", True)
        monkeypatch.setattr(task_mod, "_task_cache", None)
        monkeypatch.setattr(task_mod, "caches", fake_caches)

    @staticmethod
    async def _run_until_cancelled(mock_context: MagicMock) -> None:
        @cancellable
        async def slow(context: RequestContext) -> str:
            await asyncio.sleep(5)
            return "should not reach"

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(slow(mock_context), timeout=2)

    @pytest.mark.asyncio
    async def test_cancel_detected_after_pubsub_error(
        self, mock_context: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        redis_like = MagicMock()
        # e.g. an ACL NOPERM on SUBSCRIBE: not an OSError/ConnectionError.
        redis_like.client.pubsub.side_effect = RuntimeError("NOPERM")
        redis_like.get = AsyncMock(side_effect=[None, None, True])
        self._install(monkeypatch, redis_like)

        await self._run_until_cancelled(mock_context)

    @pytest.mark.asyncio
    async def test_cancel_detected_after_pubsub_stream_ends(
        self, mock_context: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def no_messages() -> Any:
            return
            yield  # pragma: no cover - makes this an async generator

        pubsub = MagicMock()
        pubsub.subscribe = AsyncMock()
        pubsub.listen = no_messages
        redis_like = MagicMock()
        redis_like.client.pubsub.return_value = pubsub
        redis_like.get = AsyncMock(side_effect=[None, True])
        self._install(monkeypatch, redis_like)

        await self._run_until_cancelled(mock_context)

    @pytest.mark.asyncio
    async def test_cancel_detected_after_cache_get_errors(
        self, mock_context: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        redis_like = MagicMock()
        redis_like.client.pubsub.side_effect = OSError("connection reset")
        redis_like.get = AsyncMock(
            side_effect=[RuntimeError("redis down"), RuntimeError("redis down"), True]
        )
        self._install(monkeypatch, redis_like)

        await self._run_until_cancelled(mock_context)
