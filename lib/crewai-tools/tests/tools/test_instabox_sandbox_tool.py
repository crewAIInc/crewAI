from __future__ import annotations

import base64
from dataclasses import dataclass
from importlib.metadata import requires
import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from crewai.utilities.pydantic_schema_utils import (
    sanitize_tool_params_for_openai_strict,
)
import crewai_tools
from crewai_tools import (
    InstaboxExecTool,
    InstaboxFileTool,
    InstaboxPythonTool,
)
from crewai_tools.generate_tool_specs import ToolSpecExtractor
from crewai_tools.tools.instabox_sandbox_tool import InstaboxBaseTool
from pydantic import ValidationError
import pytest


class FakeInstaboxError(Exception):
    pass


class FakeConflictError(FakeInstaboxError):
    def __init__(self, message: str, *, code: str) -> None:
        self.message = message
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class FakeExecResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    truncated: bool = False
    signal: str = ""


@dataclass(frozen=True)
class FakeFileEntry:
    name: str
    type: str
    size: int
    mode: str
    mod_time: str
    target: str = ""


@dataclass(frozen=True)
class FakeFileWritten:
    path: str
    size: int
    sha256: str = "abc123"
    mode: str = "0644"
    created: bool = True


def _make_mock_client(machine_ids: list[str] | None = None) -> MagicMock:
    ids = list(machine_ids or ["m_test_1", "m_test_2", "m_test_3"])
    client = MagicMock(name="InstaboxClient")
    client.machines = MagicMock(name="Machines")
    client.operations = MagicMock(name="Operations")
    client.files = MagicMock(name="Files")

    def _create(**_kwargs: Any) -> Any:
        mid = ids.pop(0) if ids else "m_extra"
        return SimpleNamespace(
            id=mid,
            name=f"box-{mid}",
            state="creating",
            ready=False,
            operation_id=f"op_{mid}",
        )

    client.machines.create.side_effect = _create
    client.machines.get.side_effect = lambda ref: SimpleNamespace(
        id=ref if ref.startswith("m_") else f"m_resolved_{ref}",
        name=ref,
        state="running",
        ready=True,
    )
    client.machines.wait_ready.side_effect = lambda mid, **_kw: SimpleNamespace(
        id=mid, name=f"box-{mid}", state="running", ready=True
    )
    client.machines.exec.return_value = FakeExecResult(stdout="ok\n", exit_code=0)
    client.machines.ensure_running.return_value = SimpleNamespace(
        id="m_test_1", state="running", ready=True
    )
    client.files.read_bytes.return_value = b"hello world"
    client.files.write.side_effect = lambda mid, path, data, **_kw: FakeFileWritten(
        path=path, size=len(data)
    )
    client.files.list.return_value = [
        FakeFileEntry(
            name="app.py",
            type="file",
            size=42,
            mode="0644",
            mod_time="2026-12-07T00:00:00Z",
        ),
        FakeFileEntry(
            name="link",
            type="symlink",
            size=6,
            mode="0777",
            mod_time="2026-12-07T00:00:00Z",
            target="app.py",
        ),
    ]
    client.files.exists.return_value = True
    return client


@pytest.fixture(autouse=True)
def _reset_sdk_cache() -> Any:
    InstaboxBaseTool._sdk_cache.clear()
    yield
    InstaboxBaseTool._sdk_cache.clear()


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    client = _make_mock_client()
    client_cls = MagicMock(return_value=client)
    monkeypatch.setattr(
        InstaboxBaseTool,
        "_sdk_cache",
        {
            "Client": client_cls,
            "ConflictError": FakeConflictError,
            "InstaboxError": FakeInstaboxError,
        },
    )
    return client_cls, client


# ---------------------------------------------------------------------------
# Packaging, exports, specs, and optional dependency safety
# ---------------------------------------------------------------------------


def test_exports_and_optional_extra() -> None:
    for name, cls in (
        ("InstaboxExecTool", InstaboxExecTool),
        ("InstaboxFileTool", InstaboxFileTool),
        ("InstaboxPythonTool", InstaboxPythonTool),
    ):
        assert getattr(crewai_tools, name) is cls
        assert getattr(crewai_tools.tools, name) is cls
        assert name in crewai_tools.__all__
        assert name in crewai_tools.tools.__all__

    reqs = [r for r in requires("crewai-tools") or [] if r.startswith("instabox-sdk")]
    assert reqs, "instabox-sdk must be declared in crewai-tools optional dependencies"
    assert all("extra == 'instabox'" in r.replace('"', "'") for r in reqs)


@pytest.mark.timeout(180)
def test_crewai_tools_imports_without_instabox_sdk() -> None:
    code = (
        "import sys; sys.modules['instabox'] = None; "
        "import crewai_tools; "
        "assert hasattr(crewai_tools, 'InstaboxExecTool'); "
        "assert hasattr(crewai_tools, 'InstaboxFileTool'); "
        "assert hasattr(crewai_tools, 'InstaboxPythonTool')"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_missing_sdk_raises_helpful_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "instabox", None)
    tool = InstaboxExecTool(api_key="ibk_test_key")

    with pytest.raises(ImportError) as exc_info:
        tool.run(command="echo hi")

    msg = str(exc_info.value)
    assert "instabox-sdk" in msg
    assert "crewai-tools[instabox]" in msg
    assert "uv add" in msg
    assert "pip install" in msg


def test_tool_specs_and_openai_strict_schema() -> None:
    for tool_cls, expected_name, expected_required in (
        (InstaboxExecTool, "InstaBox Sandbox Exec", ["command"]),
        (InstaboxPythonTool, "InstaBox Sandbox Python", ["code"]),
        (InstaboxFileTool, "InstaBox Sandbox Files", ["action", "path"]),
    ):
        extractor = ToolSpecExtractor()
        extractor.extract_tool_info(tool_cls)
        (spec,) = extractor.tools_spec

        assert spec["name"] == tool_cls.__name__
        assert spec["humanized_name"] == expected_name
        assert spec["package_dependencies"] == ["instabox-sdk"]
        assert [(v["name"], v["required"]) for v in spec["env_vars"]] == [
            ("INSTABOX_API_KEY", True),
            ("INSTABOX_API_URL", False),
        ]
        assert spec["run_params_schema"]["required"] == expected_required

        schema = tool_cls.model_fields["args_schema"].default.model_json_schema()
        assert '"items": {}' not in json.dumps(
            sanitize_tool_params_for_openai_strict(schema)
        )


# ---------------------------------------------------------------------------
# Configuration, SecretStr masking, and validation
# ---------------------------------------------------------------------------


def test_secret_api_key_masked_in_repr_and_passed_to_client(
    fake_sdk: tuple[MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_cls, _client = fake_sdk
    monkeypatch.setenv("INSTABOX_API_KEY", "ibk_env_secret_value")
    monkeypatch.setenv("INSTABOX_API_URL", "https://custom.instabox.example")

    tool = InstaboxExecTool()
    assert "ibk_env_secret_value" not in repr(tool)
    assert tool.api_key is not None
    assert tool.api_key.get_secret_value() == "ibk_env_secret_value"
    assert tool.base_url == "https://custom.instabox.example"

    tool.run(command="true")
    client_cls.assert_called_once_with(
        api_key="ibk_env_secret_value",
        base_url="https://custom.instabox.example",
    )


def test_template_and_snapshot_id_mutually_exclusive() -> None:
    with pytest.raises(ValidationError, match="Cannot specify both 'template' and 'snapshot_id'"):
        InstaboxExecTool(template="universal", snapshot_id="snap_123")


def test_create_params_forwarded_including_zero_auto_suspend(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxExecTool(
        api_key="ibk_test",
        template="universal",
        vcpus=4,
        mem_mib=8192,
        persistent_disk_gib=40,
        gpu="l4",
        auto_suspend_after_seconds=0,
        delete_after_seconds=1800,
        metadata={"team": "agents"},
        sandbox_timeout=90.0,
    )

    tool.run(command="echo ok")

    client.machines.create.assert_called_once_with(
        wait=False,
        template="universal",
        vcpus=4,
        mem_mib=8192,
        persistent_disk_gib=40,
        gpu="l4",
        auto_suspend_after_seconds=0,
        delete_after_seconds=1800,
        metadata={"team": "agents"},
    )
    client.operations.wait.assert_called_once_with("op_m_test_1", timeout=90.0)
    client.machines.wait_ready.assert_called_once()
    assert client.machines.wait_ready.call_args.args == ("m_test_1",)
    assert 1.0 <= client.machines.wait_ready.call_args.kwargs["timeout"] <= 90.0


def test_snapshot_id_forwarded_without_template(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxExecTool(api_key="ibk_test", snapshot_id="snap_abc")
    tool.run(command="echo ok")

    client.machines.create.assert_called_once_with(
        wait=False,
        snapshot_id="snap_abc",
    )
    client.operations.wait.assert_called_once_with("op_m_test_1", timeout=120.0)
    client.machines.wait_ready.assert_called_once()


# ---------------------------------------------------------------------------
# Lifecycle modes and active_sandbox_id
# ---------------------------------------------------------------------------


def test_ephemeral_mode_creates_and_deletes_every_call(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxExecTool(api_key="ibk_test")

    assert tool.active_sandbox_id is None
    tool.run(command="echo 1")
    tool.run(command="echo 2")
    assert tool.active_sandbox_id is None

    assert client.machines.create.call_count == 2
    assert client.machines.delete.call_count == 2
    client.machines.delete.assert_any_call(
        "m_test_1", confirm="m_test_1", wait=True, timeout=120.0
    )
    client.machines.delete.assert_any_call(
        "m_test_2", confirm="m_test_2", wait=True, timeout=120.0
    )


def test_ephemeral_mode_deletes_even_when_exec_raises(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.side_effect = RuntimeError("boom")
    tool = InstaboxExecTool(api_key="ibk_test")

    with pytest.raises(RuntimeError, match="boom"):
        tool.run(command="echo fail")

    client.machines.delete.assert_called_once_with(
        "m_test_1", confirm="m_test_1", wait=True, timeout=120.0
    )


def test_persistent_mode_reuses_sandbox_registers_atexit_and_closes(
    fake_sdk: tuple[MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client_cls, client = fake_sdk
    registered: list[Any] = []
    monkeypatch.setattr("atexit.register", registered.append)

    tool = InstaboxExecTool(api_key="ibk_test", persistent=True)
    assert tool.active_sandbox_id is None

    tool.run(command="echo 1")
    assert tool.active_sandbox_id == "m_test_1"
    tool.run(command="echo 2")
    assert tool.active_sandbox_id == "m_test_1"

    assert client.machines.create.call_count == 1
    assert client.machines.delete.call_count == 0
    assert registered == [tool.close]

    tool.close()
    assert tool.active_sandbox_id is None
    client.machines.delete.assert_called_once_with(
        "m_test_1", confirm="m_test_1", wait=True, timeout=120.0
    )
    client.close.assert_called_once()

    # Second close() is a no-op
    tool.close()
    assert client.machines.delete.call_count == 1
    assert client.close.call_count == 1


def test_persistent_close_still_closes_client_if_delete_fails(
    fake_sdk: tuple[MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client_cls, client = fake_sdk
    monkeypatch.setattr("atexit.register", lambda _fn: None)
    client.machines.delete.side_effect = FakeInstaboxError("already gone")

    tool = InstaboxExecTool(api_key="ibk_test", persistent=True)
    tool.run(command="echo 1")
    tool.close()

    client.close.assert_called_once()
    assert tool.active_sandbox_id is None


def test_attach_mode_resolves_name_and_never_creates_or_deletes(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxExecTool(api_key="ibk_test", sandbox_id="my-existing-box")

    assert tool.active_sandbox_id == "my-existing-box"
    tool.run(command="pwd")
    assert tool.active_sandbox_id == "m_resolved_my-existing-box"
    # Second call uses cached canonical ID without extra machines.get()
    tool.run(command="whoami")
    tool.close()

    client.machines.create.assert_not_called()
    client.machines.delete.assert_not_called()
    client.machines.get.assert_called_once_with("my-existing-box")
    assert client.machines.exec.call_args_list[0].args == (
        "m_resolved_my-existing-box",
        "pwd",
    )
    assert client.machines.exec.call_args_list[1].args == (
        "m_resolved_my-existing-box",
        "whoami",
    )
    client.close.assert_called_once()


def test_attach_mode_by_id_skips_get_and_resolves_name_for_file_ops(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    by_id = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_direct_123")
    by_id.run(action="exists", path="/app/a.txt")
    client.machines.get.assert_not_called()
    client.files.exists.assert_called_once_with("m_direct_123", "/app/a.txt")

    by_name = InstaboxFileTool(api_key="ibk_test", sandbox_id="named-box")
    by_name.run(action="read", path="/app/a.txt")
    client.machines.get.assert_called_once_with("named-box")
    client.files.read_bytes.assert_called_once_with(
        "m_resolved_named-box", "/app/a.txt", max_bytes=10 * 1024 * 1024
    )


@pytest.mark.parametrize("persistent", [False, True])
def test_create_wait_timeout_cleans_up_provisioned_sandbox(
    fake_sdk: tuple[MagicMock, MagicMock],
    persistent: bool,
) -> None:
    _client_cls, client = fake_sdk
    client.machines.wait_ready.side_effect = TimeoutError("not ready in time")
    tool = InstaboxExecTool(api_key="ibk_test", persistent=persistent)

    with pytest.raises(TimeoutError, match="not ready in time"):
        tool.run(command="echo hi")

    assert tool.active_sandbox_id is None
    client.machines.delete.assert_called_once_with(
        "m_test_1", confirm="m_test_1", wait=True, timeout=120.0
    )


def test_create_timeout_cleanup_retries_operation_conflict(
    fake_sdk: tuple[MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _client_cls, client = fake_sdk
    monkeypatch.setattr("time.sleep", lambda _s: None)
    client.operations.wait.side_effect = TimeoutError("create op timed out")
    client.machines.delete.side_effect = [
        FakeConflictError("create still running", code="operation_conflict"),
        None,
    ]
    tool = InstaboxExecTool(api_key="ibk_test")

    with pytest.raises(TimeoutError, match="create op timed out"):
        tool.run(command="echo hi")

    assert client.machines.delete.call_count == 2
    client.machines.delete.assert_called_with(
        "m_test_1", confirm="m_test_1", wait=True, timeout=120.0
    )


# ---------------------------------------------------------------------------
# Exec tool, timeout clamping, and auto-resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, 60),
        (45, 45),
        (600, 600),
        (9999, 600),
        (0, 1),
        (-10, 1),
    ],
)
def test_exec_timeout_clamping(
    fake_sdk: tuple[MagicMock, MagicMock],
    requested: int | None,
    expected: int,
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxExecTool(api_key="ibk_test", sandbox_id="m_1")

    result = tool.run(
        command="ls -la",
        cwd="/workspace",
        env={"FOO": "bar"},
        timeout=requested,
    )

    client.machines.exec.assert_called_once_with(
        "m_1",
        "ls -la",
        cwd="/workspace",
        env={"FOO": "bar"},
        stdin=None,
        timeout=expected,
    )
    assert result == {
        "exit_code": 0,
        "stdout": "ok\n",
        "stderr": "",
        "timed_out": False,
        "truncated": False,
    }


def test_exec_auto_resumes_once_on_machine_not_running(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.side_effect = [
        FakeConflictError("sandbox is suspended", code="machine_not_running"),
        FakeExecResult(stdout="resumed!\n", exit_code=0),
    ]
    tool = InstaboxExecTool(
        api_key="ibk_test", sandbox_id="m_paused", sandbox_timeout=75.0
    )

    result = tool.run(command="echo resumed!")

    assert result["stdout"] == "resumed!\n"
    client.machines.ensure_running.assert_called_once_with("m_paused", timeout=75.0)
    assert client.machines.exec.call_count == 2


def test_exec_does_not_swallow_other_conflict_codes(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.side_effect = FakeConflictError(
        "busy", code="operation_conflict"
    )
    tool = InstaboxExecTool(api_key="ibk_test", sandbox_id="m_1")

    with pytest.raises(FakeConflictError, match="operation_conflict"):
        tool.run(command="echo hi")

    client.machines.ensure_running.assert_not_called()


def test_exec_only_retries_once_on_repeated_not_running(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.side_effect = FakeConflictError(
        "still down", code="machine_not_running"
    )
    tool = InstaboxExecTool(api_key="ibk_test", sandbox_id="m_1")

    with pytest.raises(FakeConflictError, match="machine_not_running"):
        tool.run(command="echo hi")

    client.machines.ensure_running.assert_called_once()
    assert client.machines.exec.call_count == 2


# ---------------------------------------------------------------------------
# Python tool
# ---------------------------------------------------------------------------


def test_python_tool_uses_argv_and_stdin(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.return_value = FakeExecResult(
        stdout="45\n", stderr="", exit_code=0, timed_out=False, truncated=False
    )
    tool = InstaboxPythonTool(api_key="ibk_test", sandbox_id="m_py")

    code = "import sys; print(sum(range(int(sys.argv[1]))))"
    result = tool.run(
        code=code,
        argv=["10", "--flag"],
        env={"PYTHONUNBUFFERED": "1"},
        timeout=900,
    )

    client.machines.exec.assert_called_once_with(
        "m_py",
        ["python3", "-", "10", "--flag"],
        cwd=None,
        env={"PYTHONUNBUFFERED": "1"},
        stdin=code,
        timeout=600,
    )
    assert result == {
        "exit_code": 0,
        "stdout": "45\n",
        "stderr": "",
        "timed_out": False,
        "truncated": False,
    }


def test_python_tool_default_argv(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxPythonTool(api_key="ibk_test", sandbox_id="m_py")

    tool.run(code="print('hi')")
    client.machines.exec.assert_called_once_with(
        "m_py",
        ["python3", "-"],
        cwd=None,
        env=None,
        stdin="print('hi')",
        timeout=60,
    )


# ---------------------------------------------------------------------------
# File tool actions and validation
# ---------------------------------------------------------------------------


def test_file_tool_schema_requires_content_for_append() -> None:
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")
    with pytest.raises(ValidationError, match="action='append' requires 'content'"):
        tool.args_schema(action="append", path="/tmp/a.txt")


def test_file_tool_read_text_binary_and_non_utf8_fallback(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    client.files.read_bytes.return_value = b"hello utf8"
    assert tool.run(action="read", path="/tmp/a.txt") == {
        "path": "/tmp/a.txt",
        "encoding": "utf-8",
        "content": "hello utf8",
    }
    client.files.read_bytes.assert_called_with(
        "m_f", "/tmp/a.txt", max_bytes=10 * 1024 * 1024
    )

    assert tool.run(action="read", path="/tmp/a.txt", binary=True) == {
        "path": "/tmp/a.txt",
        "encoding": "base64",
        "content": base64.b64encode(b"hello utf8").decode("ascii"),
    }

    raw_bin = b"\x80\x81\xfe\xff"
    client.files.read_bytes.return_value = raw_bin
    assert tool.run(action="read", path="/tmp/bin.dat") == {
        "path": "/tmp/bin.dat",
        "encoding": "base64",
        "content": base64.b64encode(raw_bin).decode("ascii"),
        "note": "File was not valid utf-8; returned as base64.",
    }


def test_file_tool_read_respects_max_read_bytes(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f", max_read_bytes=1024)

    client.files.read_bytes.side_effect = FakeInstaboxError("file_too_large")
    with pytest.raises(FakeInstaboxError, match="file_too_large"):
        tool.run(action="read", path="/tmp/huge.bin")

    client.files.read_bytes.assert_called_once_with(
        "m_f", "/tmp/huge.bin", max_bytes=1024
    )

    with pytest.raises(ValidationError):
        InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f", max_read_bytes=0)


def test_file_tool_read_auto_resumes_on_not_running(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.files.read_bytes.side_effect = [
        FakeConflictError("paused", code="machine_not_running"),
        b"after resume",
    ]
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    result = tool.run(action="read", path="/tmp/a.txt")
    assert result["content"] == "after resume"
    client.machines.ensure_running.assert_called_once_with("m_f", timeout=120.0)


def test_file_tool_write_text_empty_and_binary(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    res = tool.run(
        action="write", path="/app/run.sh", content="#!/bin/sh\n", mode="0755"
    )
    assert res == {"status": "written", "path": "/app/run.sh", "bytes": 10}
    client.files.write.assert_called_with(
        "m_f", "/app/run.sh", b"#!/bin/sh\n", mode="0755", parents=True
    )

    # Omitted content creates an empty file
    res_empty = tool.run(action="write", path="/app/empty.txt")
    assert res_empty == {"status": "written", "path": "/app/empty.txt", "bytes": 0}
    client.files.write.assert_called_with(
        "m_f", "/app/empty.txt", b"", mode=None, parents=True
    )

    # Binary write decodes base64
    raw = b"\x00\x01\x02\xff"
    res_bin = tool.run(
        action="write",
        path="/app/data.bin",
        content=base64.b64encode(raw).decode("ascii"),
        binary=True,
    )
    assert res_bin == {"status": "written", "path": "/app/data.bin", "bytes": 4}
    client.files.write.assert_called_with(
        "m_f", "/app/data.bin", raw, mode=None, parents=True
    )


def test_file_tool_append_text_and_binary(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.return_value = FakeExecResult(stdout="15\n", exit_code=0)
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    res = tool.run(action="append", path="/app/out.log", content="hello")
    assert res == {
        "status": "appended",
        "path": "/app/out.log",
        "appended_bytes": 5,
        "total_bytes": 15,
    }

    write_args = client.files.write.call_args
    temp_path = write_args.args[1]
    assert temp_path.startswith("/tmp/.crewai-append-")
    assert write_args.args[2] == b"hello"
    assert write_args.kwargs == {"mode": "0600", "parents": True}

    exec_cmd = client.machines.exec.call_args.args[1]
    assert exec_cmd[:2] == ["/bin/bash", "-c"]
    assert exec_cmd[4:] == [temp_path, "/app/out.log", "/app"]
    assert client.machines.exec.call_args.kwargs["env"] == {"PATH": "/usr/bin:/bin"}

    # Binary append
    raw = b"\xde\xad\xbe\xef"
    client.machines.exec.return_value = FakeExecResult(stdout="19\n", exit_code=0)
    res_bin = tool.run(
        action="append",
        path="/app/out.bin",
        content=base64.b64encode(raw).decode("ascii"),
        binary=True,
    )
    assert res_bin == {
        "status": "appended",
        "path": "/app/out.bin",
        "appended_bytes": 4,
        "total_bytes": 19,
    }
    assert client.files.write.call_args.args[2] == raw


def test_file_tool_append_cleans_up_temp_file_on_failure(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    client.machines.exec.return_value = FakeExecResult(
        exit_code=1, stderr="permission denied"
    )
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    with pytest.raises(RuntimeError, match="append failed"):
        tool.run(action="append", path="/root/locked.txt", content="chunk")

    temp_path = client.files.write.call_args.args[1]
    client.files.remove.assert_called_once_with("m_f", temp_path)

    # Also cleans up if exec raises directly
    client.files.remove.reset_mock()
    client.machines.exec.side_effect = FakeInstaboxError("network error")
    with pytest.raises(FakeInstaboxError, match="network error"):
        tool.run(action="append", path="/root/locked.txt", content="chunk")

    temp_path_2 = client.files.write.call_args.args[1]
    client.files.remove.assert_called_once_with("m_f", temp_path_2)


def test_file_tool_list_delete_exists(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    listed = tool.run(action="list", path="/app")
    assert listed == {
        "path": "/app",
        "entries": [
            {
                "name": "app.py",
                "type": "file",
                "size": 42,
                "mode": "0644",
                "mod_time": "2026-12-07T00:00:00Z",
                "target": "",
            },
            {
                "name": "link",
                "type": "symlink",
                "size": 6,
                "mode": "0777",
                "mod_time": "2026-12-07T00:00:00Z",
                "target": "app.py",
            },
        ],
    }

    deleted = tool.run(action="delete", path="/app/old")
    assert deleted == {"status": "deleted", "path": "/app/old"}
    client.files.remove.assert_called_once_with("m_f", "/app/old")

    client.files.exists.return_value = False
    assert tool.run(action="exists", path="/app/old") == {
        "path": "/app/old",
        "exists": False,
    }


def test_file_tool_mkdir_with_and_without_mode(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    res = tool.run(action="mkdir", path="/app/sub/dir")
    assert res == {"status": "created", "path": "/app/sub/dir"}
    client.machines.exec.assert_called_once_with(
        "m_f",
        ["/bin/mkdir", "-p", "--", "/app/sub/dir"],
        cwd=None,
        env={"PATH": "/usr/bin:/bin"},
        stdin=None,
        timeout=60,
    )

    client.machines.exec.reset_mock()
    res_mode = tool.run(action="mkdir", path="/app/private", mode="0700")
    assert res_mode == {"status": "created", "path": "/app/private", "mode": "0700"}
    assert client.machines.exec.call_count == 2
    assert client.machines.exec.call_args_list[0].args[1] == [
        "/bin/mkdir",
        "-p",
        "--",
        "/app/private",
    ]
    assert client.machines.exec.call_args_list[1].args[1] == [
        "/bin/chmod",
        "0700",
        "--",
        "/app/private",
    ]


def test_file_tool_info_success_and_not_found(
    fake_sdk: tuple[MagicMock, MagicMock],
) -> None:
    _client_cls, client = fake_sdk
    payload = {
        "path": "/app/my file.py",
        "name": "my file.py",
        "type": "file",
        "size": 128,
        "mode": "0644",
        "mod_time": "2026-12-07T12:00:00+00:00",
        "is_dir": False,
    }
    client.machines.exec.return_value = FakeExecResult(
        stdout=json.dumps(payload) + "\n", exit_code=0
    )
    tool = InstaboxFileTool(api_key="ibk_test", sandbox_id="m_f")

    res = tool.run(action="info", path="/app/my file.py")
    assert res == payload
    argv = client.machines.exec.call_args.args[1]
    assert argv[:3] == ["/usr/bin/python3", "-I", "-c"]
    assert argv[4] == "/app/my file.py"
    assert client.machines.exec.call_args.kwargs["cwd"] == "/"
    assert client.machines.exec.call_args.kwargs["env"] == {
        "PYTHONSAFEPATH": "1",
        "PATH": "/usr/bin:/bin",
    }

    client.machines.exec.return_value = FakeExecResult(
        exit_code=1, stderr="FileNotFoundError: [Errno 2] No such file or directory"
    )
    with pytest.raises(FileNotFoundError, match="/app/missing"):
        tool.run(action="info", path="/app/missing")
