"""Daytona sandbox tools, with autospecs of the real SDK classes and its errors."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import contextvars
from datetime import datetime, timezone
import json
import logging
import subprocess
import sys
import threading
from typing import Any
from unittest.mock import MagicMock, create_autospec

from crewai.tools import BaseTool
from crewai_tools import DaytonaExecTool, DaytonaFileTool, DaytonaPythonTool
from crewai_tools.generate_tool_specs import ToolSpecExtractor
from crewai_tools.tools.daytona_sandbox_tool import DaytonaBaseTool
from daytona import Daytona, DaytonaConfig
import daytona.v2 as v2
from pydantic import TypeAdapter, ValidationError
import pytest


TOOLS = [DaytonaExecTool, DaytonaPythonTool, DaytonaFileTool]


def make_sandbox(sandbox_id: str = "sbx_1", state: str = "started") -> MagicMock:
    sandbox = create_autospec(v2.Sandbox, instance=True)
    sandbox.id = sandbox_id
    sandbox.state = state
    sandbox.start_pending = False
    sandbox.process = create_autospec(v2.ProcessService, instance=True)
    sandbox.process.run.return_value = process_result()
    sandbox.fs = create_autospec(v2.FileSystemService, instance=True)
    return sandbox


def process_result(output: str = "", **kwargs: Any) -> v2.ProcessResult:
    fields = {"reason": "exited", "exit_code": 0, "process_id": "p_1", **kwargs}
    return v2.ProcessResult(output=output, stdout=output, **fields)


@pytest.fixture(autouse=True)
def daytona_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DAYTONA_API_URL", "DAYTONA_V2_API_URL", "DAYTONA_TARGET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY", "test-key")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The v2 client every tool gets; each create() starts a new sandbox."""
    real = Daytona(DaytonaConfig(api_key="test-key")).v2
    fake = create_autospec(type(real), instance=True)
    fake.create.side_effect = (make_sandbox(f"sbx_{n}") for n in range(1, 10))
    monkeypatch.setattr(DaytonaBaseTool, "_get_client", lambda self: fake)
    return fake


@pytest.fixture
def exit_hooks(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Collect the exit hooks, so that no test leaves one in the test process."""
    hooks: list[Any] = []
    monkeypatch.setattr(threading, "_register_atexit", lambda *a: hooks.append(a))
    yield hooks


def deleted(client: MagicMock) -> list[str]:
    return [call.args[0] for call in client.delete.call_args_list]


class TestSettings:
    @pytest.mark.parametrize("tool_class", TOOLS)
    def test_refuses_the_url_of_another_server(
        self, tool_class: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValidationError, match="only on Daytona Cloud"):
            tool_class(api_url="https://daytona.example.com/api")

        monkeypatch.setenv("DAYTONA_API_URL", "https://daytona.example.com/api")
        with pytest.raises(ValidationError, match="only on Daytona Cloud"):
            tool_class()
        tool_class(api_url=None)

    def test_accepts_the_daytona_cloud_url_of_v0(self) -> None:
        DaytonaExecTool(api_url="https://app.daytona.io/api/")

    @pytest.mark.parametrize(
        "url",
        [
            "https://daytona.example.com",
            "http://api.daytona.com",
            "https://api.daytona.com.example.com",
            "https://api.daytona.com@example.com",
        ],
    )
    @pytest.mark.parametrize("settings", [{}, {"sandbox_id": "sbx_1"}])
    def test_refuses_another_v2_server_before_any_request(
        self, settings: dict[str, Any], url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build_client = create_autospec(Daytona)
        monkeypatch.setattr("daytona.Daytona", build_client)
        tool = DaytonaExecTool(**settings)
        monkeypatch.setenv("DAYTONA_V2_API_URL", url)

        with pytest.raises(ValueError, match="DAYTONA_V2_API_URL names another server"):
            tool.run(command="true")

        build_client.assert_not_called()

    @pytest.mark.parametrize("url", ["", v2.DEFAULT_V2_API_URL, "https://api.daytona.com/"])
    def test_accepts_the_v2_url_of_daytona_cloud(
        self, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DAYTONA_V2_API_URL", url)

        assert DaytonaExecTool()._get_client()

    @pytest.mark.parametrize(
        "name",
        [
            "auto_archive_interval",
            "auto_delete_interval",
            "ephemeral",
            "network_allow_list",
            "network_block_all",
            "public",
        ],
    )
    def test_refuses_create_params_that_v2_does_not_have(self, name: str) -> None:
        with pytest.raises(ValidationError, match=f"'{name}'") as error:
            DaytonaExecTool(create_params={name: 1, "env": {"TOKEN": "s3cret"}})

        assert "s3cret" not in str(error.value)

    def test_refuses_another_language_than_python(self) -> None:
        with pytest.raises(ValidationError, match="'language' can only be 'python'"):
            DaytonaPythonTool(create_params={"language": "typescript"})

    def test_refuses_an_unlimited_wait_for_a_sandbox(self) -> None:
        with pytest.raises(ValidationError, match="greater than 0"):
            DaytonaExecTool(sandbox_timeout=0)

    def test_create_params_survive_a_checkpoint(self) -> None:
        tool = DaytonaExecTool(
            create_params={"snapshot": "py", "auto_stop_interval": 30}
        )

        tools = TypeAdapter(list[BaseTool])
        saved = tools.dump_python([tool], mode="json")
        (restored,) = tools.validate_python(saved, context={"from_checkpoint": True})

        assert isinstance(restored, DaytonaExecTool)
        assert restored.create_params == tool.create_params

    def test_tool_spec_does_not_offer_the_api_url_variable(self) -> None:
        extractor = ToolSpecExtractor()
        extractor.extract_tool_info(DaytonaExecTool)
        (spec,) = extractor.tools_spec

        assert [v["name"] for v in spec["env_vars"]] == [
            "DAYTONA_API_KEY",
            "DAYTONA_TARGET",
        ]

    def test_missing_sdk_error_names_the_extra(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "daytona.v2", None)

        with pytest.raises(ImportError, match=r"crewai-tools\[daytona\]"):
            DaytonaExecTool().run(command="true")


class TestCreate:
    def test_sets_a_lifetime_and_limits_the_wait_for_capacity(
        self, client: MagicMock
    ) -> None:
        DaytonaExecTool(sandbox_timeout=29.5).run(command="true")

        (image,), options = client.create.call_args
        assert image is None
        assert options["wait_seconds"] == options["create_timeout_seconds"] == 30
        assert options["lifecycle_policy"] == {
            "timeout_seconds": 86_400,
            "on_timeout": "delete",
            "idle_expiry_seconds": 3_600,
            "on_idle_timeout": "delete",
        }

    def test_translates_v0_create_params(self, client: MagicMock) -> None:
        DaytonaExecTool(
            target="eu",
            create_params={
                "language": "python",
                "snapshot": "my-image",
                "env_vars": {"FLAG": "1"},
                "os_user": "app",
                "labels": {"owner": "crew"},
                "auto_stop_interval": 30,
            },
        ).run(command="true")

        (image,), options = client.create.call_args
        assert image == "my-image"
        assert options["region"] == "eu"
        assert options["env"] == {"FLAG": "1"}
        assert options["user"] == "app"
        assert options["labels"] == {"owner": "crew"}
        assert options["lifecycle_policy"]["idle_expiry_seconds"] == 1_800
        assert options["lifecycle_policy"]["on_idle_timeout"] == "delete"

    @pytest.mark.parametrize(
        ("create_params", "policy"),
        [
            (
                {"auto_stop_interval": 0},
                {
                    "timeout_seconds": 86_400,
                    "on_timeout": "delete",
                    "idle_expiry_seconds": -1,
                },
            ),
            (
                {"lifecycle_policy": {"timeout_seconds": 600}},
                {
                    "timeout_seconds": 600,
                    "idle_expiry_seconds": 3_600,
                    "on_idle_timeout": "delete",
                },
            ),
        ],
    )
    def test_always_sets_the_lifetime(
        self,
        client: MagicMock,
        create_params: dict[str, Any],
        policy: dict[str, Any],
    ) -> None:
        DaytonaExecTool(create_params=create_params).run(command="true")

        assert client.create.call_args.kwargs["lifecycle_policy"] == policy

    def test_named_sandboxes_are_never_shared_between_calls(
        self, client: MagicMock
    ) -> None:
        tool = DaytonaExecTool(create_params={"name": "crew"})
        tool.run(command="true")
        tool.run(command="true")

        first, second = client.create.call_args_list
        assert first.kwargs["idempotency_key"] != second.kwargs["idempotency_key"]

    def test_uses_a_sandbox_that_starts_after_create_returned(
        self, client: MagicMock
    ) -> None:
        sandbox = make_sandbox(state="queued")
        client.create.side_effect = [sandbox]

        DaytonaExecTool().run(command="true")

        sandbox.wait.assert_called_once()
        sandbox.process.run.assert_called_once()

    def test_deletes_a_sandbox_that_is_still_queued_after_the_wait(
        self, client: MagicMock
    ) -> None:
        sandbox = make_sandbox(state="queued")
        sandbox.wait.side_effect = v2.RequestTimeoutError("still queued")
        client.create.side_effect = [sandbox]

        with pytest.raises(v2.RequestTimeoutError, match="still queued"):
            DaytonaExecTool(sandbox_timeout=1).run(command="true")

        assert deleted(client) == ["sbx_1"]
        sandbox.process.run.assert_not_called()

    @pytest.mark.parametrize(
        "error",
        [
            v2.QueueTimeoutError("sbx_9", "error", operation="create"),
            v2.SandboxTerminalStateError("sbx_9", "error", operation="create"),
        ],
    )
    @pytest.mark.parametrize("persistent", [False, True])
    def test_deletes_a_sandbox_that_failed_to_start(
        self,
        client: MagicMock,
        exit_hooks: list[Any],
        error: Exception,
        persistent: bool,
    ) -> None:
        client.create.side_effect = [error, make_sandbox("sbx_10")]
        tool = DaytonaExecTool(persistent=persistent)

        with pytest.raises(type(error)):
            tool.run(command="true")
        assert deleted(client) == ["sbx_9"]

        assert tool.run(command="true")["exit_code"] == 0

    def test_does_not_retry_when_a_limit_is_reached(self, client: MagicMock) -> None:
        client.create.side_effect = v2.LimitExceededError("limit reached")

        with pytest.raises(v2.LimitExceededError):
            DaytonaExecTool().run(command="true")

        assert client.create.call_count == 1
        assert deleted(client) == []


class TestEphemeral:
    def test_each_call_gets_its_own_sandbox_and_deletes_it(
        self, client: MagicMock
    ) -> None:
        tool = DaytonaExecTool()
        tool.run(command="true")
        tool.run(command="true")

        assert deleted(client) == ["sbx_1", "sbx_2"]
        assert tool.active_sandbox_id is None

    def test_deletes_the_sandbox_when_the_command_fails(
        self, client: MagicMock
    ) -> None:
        sandbox = make_sandbox()
        sandbox.process.run.side_effect = v2.BadRequestError("no such directory")
        client.create.side_effect = [sandbox]

        with pytest.raises(v2.BadRequestError):
            DaytonaExecTool().run(command="true", cwd="/nope")

        assert deleted(client) == ["sbx_1"]

    def test_a_failed_delete_is_logged_and_keeps_the_result(
        self, client: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        client.delete.side_effect = v2.RequestTimeoutError("timed out")

        with caplog.at_level(logging.WARNING):
            result = DaytonaExecTool().run(command="true")

        assert result["exit_code"] == 0
        assert "Could not delete Daytona sandbox sbx_1" in caplog.text


class TestPersistent:
    def test_reuses_one_sandbox_until_close(
        self, client: MagicMock, exit_hooks: list[Any]
    ) -> None:
        tool = DaytonaExecTool(persistent=True)
        tool.run(command="true")
        tool.run(command="true")

        assert client.create.call_count == 1
        assert tool.active_sandbox_id == "sbx_1"
        assert deleted(client) == []

        tool.close()
        tool.close()
        assert deleted(client) == ["sbx_1"]
        assert tool.active_sandbox_id is None

    def test_a_late_state_read_does_not_replace_a_running_sandbox(
        self, client: MagicMock, exit_hooks: list[Any]
    ) -> None:
        sandbox = make_sandbox()
        client.create.side_effect = [sandbox]
        tool = DaytonaExecTool(persistent=True)
        tool.run(command="true")

        sandbox.state = "creating"
        tool.run(command="true")

        assert client.create.call_count == 1

    @pytest.mark.parametrize("gone", ["state", "not found"])
    def test_replaces_a_sandbox_that_reached_its_timeout(
        self,
        client: MagicMock,
        exit_hooks: list[Any],
        caplog: pytest.LogCaptureFixture,
        gone: str,
    ) -> None:
        expired = make_sandbox("sbx_old")
        client.create.side_effect = [expired, make_sandbox("sbx_new")]
        tool = DaytonaExecTool(persistent=True)
        tool.run(command="true")

        if gone == "state":
            expired.state = "destroyed"
        else:
            expired.refresh_data.side_effect = v2.NotFoundError("not found")
        with caplog.at_level(logging.WARNING):
            tool.run(command="true")

        assert tool.active_sandbox_id == "sbx_new"
        assert "sbx_old reached its idle or lifetime timeout" in caplog.text

    def test_exit_hook_deletes_the_sandbox_only_in_its_own_process(
        self,
        client: MagicMock,
        exit_hooks: list[Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool = DaytonaExecTool(persistent=True)
        tool.run(command="true")
        tool.close()
        tool.run(command="true")
        ((hook, *args),) = exit_hooks

        with monkeypatch.context() as child:
            child.setattr("os.getpid", lambda: -1)
            hook(*args)
        assert deleted(client) == ["sbx_1"]

        hook(*args)
        assert deleted(client) == ["sbx_1", "sbx_2"]

    @pytest.mark.timeout(180)  # a fresh interpreter importing crewai is slow under load
    def test_the_sdk_accepts_requests_from_the_exit_hook(self) -> None:
        """The SDK refuses requests from `atexit`, so check with a real client."""
        code = """
import daytona.v2.daytona as sdk
sdk.DEFAULT_V2_API_URL = "http://localhost:9"  # nothing listens here
from crewai_tools.tools.daytona_sandbox_tool import DaytonaExecTool

class Sandbox:
    id = "sbx_1"

class Tool(DaytonaExecTool):
    def _create_sandbox(self):
        return Sandbox()

    def _delete_sandbox(self, sandbox_id):
        try:
            self._get_client().delete(sandbox_id, timeout=5)
        except Exception as error:
            print(sandbox_id, type(error).__name__)

Tool(api_key="test-key", persistent=True)._acquire_sandbox()
"""
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )

        assert done.stdout.split() == ["sbx_1", "ConnectionError"], done.stderr


class TestAttach:
    def test_uses_the_sandbox_with_this_id_and_never_deletes_it(
        self, client: MagicMock
    ) -> None:
        sandbox = client.get.return_value = make_sandbox("sbx_mine")
        tool = DaytonaExecTool(sandbox_id="sbx_mine")

        tool.run(command="true")
        tool.close()

        sandbox.process.run.assert_called_once()
        assert tool.active_sandbox_id == "sbx_mine"
        client.create.assert_not_called()
        client.delete.assert_not_called()

    def test_finds_a_sandbox_by_name(self, client: MagicMock) -> None:
        newest, older = make_sandbox("sbx_2"), make_sandbox("sbx_1")
        client.get.side_effect = v2.NotFoundError("not found")
        client.find_by_name.return_value = (newest, older)

        DaytonaExecTool(sandbox_id="my-sandbox").run(command="true")

        client.find_by_name.assert_called_once_with("my-sandbox")
        newest.process.run.assert_called_once()

    def test_explains_that_v0_sandboxes_are_not_in_v2(self, client: MagicMock) -> None:
        client.get.side_effect = v2.NotFoundError("not found")
        client.find_by_name.return_value = ()

        with pytest.raises(ValueError, match="created on Daytona v0"):
            DaytonaExecTool(sandbox_id="old").run(command="true")

    @pytest.mark.parametrize(
        ("state", "start_pending", "waits"),
        [
            ("started", False, False),
            ("queued", False, True),
            ("creating", False, True),
            ("stopped", True, True),
            ("stopped", False, False),
        ],
    )
    def test_follows_a_start_that_is_under_way(
        self, client: MagicMock, state: str, start_pending: bool, waits: bool
    ) -> None:
        sandbox = client.get.return_value = make_sandbox(state=state)
        sandbox.start_pending = start_pending

        DaytonaExecTool(sandbox_id="sbx_1").run(command="true")

        assert sandbox.wait.called is waits
        sandbox.start.assert_not_called()


class TestProcesses:
    def test_exec_runs_a_shell_command(self, client: MagicMock) -> None:
        sandbox = make_sandbox()
        sandbox.process.run.return_value = process_result("a\nb\n", exit_code=3)
        client.create.side_effect = [sandbox]

        result = DaytonaExecTool().run(
            command="make", cwd="src", env={"CI": "1"}, timeout=30
        )

        assert result == {"exit_code": 3, "result": "a\nb\n", "reason": "exited"}
        sandbox.process.run.assert_called_once_with(
            "make", argv=None, cwd="src", env={"CI": "1"}, execution_timeout=30
        )

    def test_python_runs_a_script_with_arguments(self, client: MagicMock) -> None:
        sandbox = make_sandbox()
        client.create.side_effect = [sandbox]

        DaytonaPythonTool().run(code="print(1)", argv=["--n", "a b"], env={"Q": "1"})

        call = sandbox.process.run.call_args
        assert call.args == (None,)
        assert call.kwargs["argv"] == [
            "python3",
            "-u",
            "-c",
            "print(1)",
            "--n",
            "a b",
        ]
        assert call.kwargs["env"] == {"Q": "1"}

    @pytest.mark.parametrize(("timeout", "limit"), [(None, 600), (0, 0), (5, 5)])
    @pytest.mark.parametrize(
        ("tool_class", "arguments"),
        [(DaytonaExecTool, {"command": "x"}), (DaytonaPythonTool, {"code": "x"})],
    )
    def test_a_call_without_a_timeout_still_ends(
        self,
        client: MagicMock,
        tool_class: Any,
        arguments: dict[str, str],
        timeout: int | None,
        limit: int,
    ) -> None:
        sandbox = make_sandbox()
        client.create.side_effect = [sandbox]

        tool_class().run(**arguments, timeout=timeout)

        assert sandbox.process.run.call_args.kwargs["execution_timeout"] == limit

    def test_reports_a_command_that_ran_out_of_time(self, client: MagicMock) -> None:
        sandbox = make_sandbox()
        sandbox.process.run.return_value = process_result(
            "partial", reason="timed_out", exit_code=None
        )
        client.create.side_effect = [sandbox]

        assert DaytonaExecTool().run(command="sleep 9", timeout=1) == {
            "exit_code": None,
            "result": "partial",
            "reason": "timed_out",
        }


def test_tools_leave_the_thread_of_a_running_event_loop(
    client: MagicMock, exit_hooks: list[Any]
) -> None:
    """The synchronous SDK client raises when its caller's thread runs a loop."""
    request = contextvars.ContextVar("request", default="none")
    seen: list[tuple[str, str]] = []

    def record(call: str) -> Any:
        def on_call(*args: Any, **kwargs: Any) -> Any:
            with pytest.raises(RuntimeError, match="no running event loop"):
                asyncio.get_running_loop()
            seen.append((call, request.get()))
            return process_result() if call == "run" else sandbox

        return on_call

    sandbox = make_sandbox()
    client.create.side_effect = record("create")
    sandbox.process.run.side_effect = record("run")
    client.delete.side_effect = record("delete")

    async def main() -> None:
        request.set("r1")
        tool = DaytonaExecTool(persistent=True)
        tool.run(command="true")
        tool.close()

    asyncio.run(main())

    assert seen == [("create", "r1"), ("run", "r1"), ("delete", "r1")]


class TestFiles:
    @pytest.fixture
    def sandbox(self, client: MagicMock) -> MagicMock:
        sandbox = client.get.return_value = make_sandbox()
        return sandbox

    @pytest.fixture
    def files(self, sandbox: MagicMock) -> DaytonaFileTool:
        return DaytonaFileTool(sandbox_id="sbx_1")

    def test_schema_is_accepted_for_function_calling(self) -> None:
        # OpenAI and Anthropic refuse these keywords at the top level of a schema.
        schema = DaytonaFileTool.model_fields["args_schema"].default.model_json_schema()

        assert not {"allOf", "anyOf", "oneOf", "if"} & schema.keys()

    @pytest.mark.parametrize(
        ("arguments", "missing"),
        [
            ({"action": "read"}, "'path'"),
            ({"action": "append", "path": "/a"}, "'content'"),
            ({"action": "move", "path": "/a"}, "'destination'"),
            ({"action": "find", "path": "/a"}, "'pattern'"),
            ({"action": "chmod", "path": "/a"}, "'mode'"),
            ({"action": "replace", "paths": ["/a"], "pattern": "x"}, "'replacement'"),
        ],
    )
    def test_names_a_missing_argument(
        self,
        client: MagicMock,
        files: DaytonaFileTool,
        arguments: dict[str, Any],
        missing: str,
    ) -> None:
        with pytest.raises(ValueError, match=f"requires.*{missing}"):
            files.run(**arguments)

        client.get.assert_not_called()

    def test_reads_text_and_binary(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        sandbox.fs.read_bytes.return_value = b"hi"
        assert files.run(action="read", path="/a") == {
            "path": "/a",
            "encoding": "utf-8",
            "content": "hi",
        }
        assert files.run(action="read", path="/a", binary=True)["content"] == "aGk="

    def test_write_does_not_touch_an_existing_directory(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        # In v2, mkdir on an existing directory sets its mode, so a write to
        # /tmp/a.txt must not call it; write_bytes creates missing parents.
        result = files.run(action="write", path="/tmp/a.txt", content="é")

        assert result == {"status": "written", "path": "/tmp/a.txt", "bytes": 2}
        sandbox.fs.write_bytes.assert_called_once_with("/tmp/a.txt", "é".encode())
        sandbox.fs.mkdir.assert_not_called()

    def test_append_adds_the_chunk_in_the_sandbox(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        sandbox.fs.stat.return_value.size = 9

        result = files.run(action="append", path="/data/my log.txt", content="abc")

        assert (result["appended_bytes"], result["total_bytes"]) == (3, 9)
        temp_path, chunk = sandbox.fs.write_bytes.call_args.args
        assert chunk == b"abc"
        (command,) = sandbox.process.run.call_args.args
        assert command.startswith(
            f"mkdir -p /data && cat {temp_path} >> '/data/my log.txt';"
        )

    def test_append_reports_a_failure(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        sandbox.process.run.return_value = process_result("denied", exit_code=1)

        with pytest.raises(RuntimeError, match="denied"):
            files.run(action="append", path="/a", content="x")

        sandbox.fs.remove.assert_called_once()

    def test_resolves_relative_paths_like_the_shell(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        sandbox.process.run.return_value = process_result("/root\n")
        sandbox.fs.replace.return_value = v2.ListResult(items=[])

        files.run(action="write", path="work/a.py", content="")
        files.run(action="move", path="work/a.py", destination="/opt/b.py")
        files.run(
            action="replace", paths=["a.py", "/b.py"], pattern="x", replacement="y"
        )

        assert sandbox.fs.write_bytes.call_args.args[0] == "/root/work/a.py"
        sandbox.fs.move.assert_called_once_with("/root/work/a.py", "/opt/b.py")
        sandbox.fs.replace.assert_called_once_with(["/root/a.py", "/b.py"], "x", "y")

    def test_lists_and_describes_files(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        info = v2.FileInfo(
            name="a.py",
            path="/w/a.py",
            size=3,
            is_dir=False,
            mode="-rw-r--r--",
            permissions="0644",
            owner="0",
            group="0",
            modified_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            mod_time="2026-01-01 00:00:00 +0000 UTC",
        )
        sandbox.fs.list.return_value = v2.ListResult(items=[info])
        sandbox.fs.stat.return_value = info
        expected = {
            "name": "a.py",
            "size": 3,
            "mode": "-rw-r--r--",
            "permissions": "0644",
            "is_dir": False,
            "mod_time": "2026-01-01 00:00:00 +0000 UTC",
            "owner": "0",
            "group": "0",
        }

        assert files.run(action="list", path="/w") == {
            "path": "/w",
            "entries": [expected],
        }
        assert files.run(action="info", path="/w/a.py") == expected
        json.dumps(expected)

    @pytest.mark.parametrize(
        "error",
        [
            v2.FileNotFoundError("no such file"),
            v2.BadRequestError("/a: Not a directory"),
        ],
    )
    def test_exists_is_false_for_a_missing_path(
        self, sandbox: MagicMock, files: DaytonaFileTool, error: Exception
    ) -> None:
        sandbox.fs.stat.side_effect = error

        assert files.run(action="exists", path="/a/b") == {
            "path": "/a/b",
            "exists": False,
        }

    def test_exists_does_not_hide_other_errors(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        sandbox.fs.stat.side_effect = v2.SandboxNotRunningError("sandbox not running")

        with pytest.raises(v2.SandboxNotRunningError):
            files.run(action="exists", path="/a")

    def test_searches_and_changes_files(
        self, sandbox: MagicMock, files: DaytonaFileTool
    ) -> None:
        sandbox.fs.grep.return_value = v2.FileSearchResult(
            items=[v2.FileMatch(file="/w/a.py", line=2, content="# TODO")]
        )
        sandbox.fs.glob.return_value = v2.FileSearchResult(items=["/w/a.py"])
        sandbox.fs.replace.return_value = v2.ListResult(
            items=[v2.ReplaceResult(file="/w/a.py", success=True)]
        )

        assert files.run(action="find", path="/w", pattern="TODO")["matches"] == [
            {"file": "/w/a.py", "line": 2, "content": "# TODO"}
        ]
        assert files.run(action="search", path="/w", pattern="*.py")["files"] == [
            "/w/a.py"
        ]
        assert files.run(
            action="replace", paths=["/w/a.py"], pattern="a", replacement="b"
        )["results"] == [{"file": "/w/a.py", "success": True, "error": None}]

        files.run(action="chmod", path="/w/a.py", mode="755")
        sandbox.fs.chmod.assert_called_once_with(
            "/w/a.py", mode="755", owner=None, group=None
        )
        files.run(action="mkdir", path="/w/new")
        sandbox.fs.mkdir.assert_called_once_with("/w/new", mode="0755")
        files.run(action="delete", path="/w/new", recursive=True)
        sandbox.fs.remove.assert_called_once_with("/w/new", recursive=True)
