import base64
import os
import time
from unittest.mock import MagicMock, call, patch

from crewai_tools import SandcoveryExecTool, SandcoveryFileTool
import pytest
import sandcovery
from sandcovery import ExecResult, FileEntry, FileList


@pytest.fixture(autouse=True)
def api_key():
    with patch.dict(os.environ, {"SANDCOVERY_API_KEY": "test_key"}):
        yield


@pytest.fixture
def client():
    client = MagicMock(name="Sandcovery")
    client.sandboxes.create.return_value = MagicMock(id="sbx_1")
    with patch.object(sandcovery, "Sandcovery", return_value=client) as client_class:
        client.client_class = client_class
        yield client


def test_exec_creates_runs_and_destroys_per_call(client):
    client.sandboxes.exec.return_value = ExecResult(
        exit_code=3, stdout="out\n", stderr="err\n", duration_ms=5
    )
    tool = SandcoveryExecTool(slug="sandcovery/2x4", ttl_seconds=120, envs={"A": "1"})

    result = tool.run(command="exit 3", cwd="/tmp", envs={"B": "2"}, timeout=30)

    client.client_class.assert_called_once_with("test_key")
    client.sandboxes.create.assert_called_once_with(
        slug="sandcovery/2x4", image=None, ttl_seconds=120, env={"A": "1"}
    )
    client.sandboxes.exec.assert_called_once_with(
        "sbx_1", "exit 3", cwd="/tmp", env={"B": "2"}, timeout_seconds=30
    )
    client.sandboxes.destroy.assert_called_once_with("sbx_1")
    assert result == {"exit_code": 3, "stdout": "out\n", "stderr": "err\n"}


def test_exec_destroys_sandbox_when_command_fails(client):
    client.sandboxes.exec.side_effect = RuntimeError("provider failed")
    tool = SandcoveryExecTool()

    with pytest.raises(RuntimeError):
        tool._run(command="ls")

    client.sandboxes.destroy.assert_called_once_with("sbx_1")


def test_persistent_reuses_one_sandbox_until_close(client):
    client.sandboxes.exec.return_value = ExecResult(
        exit_code=0, stdout="", stderr="", duration_ms=1
    )
    tool = SandcoveryExecTool(persistent=True)

    tool.run(command="a")
    tool.run(command="b")
    client.sandboxes.create.assert_called_once()
    client.sandboxes.destroy.assert_not_called()

    tool.close()
    tool.close()
    client.sandboxes.destroy.assert_called_once_with("sbx_1")


def test_persistent_recreates_sandbox_after_ttl(client):
    client.sandboxes.create.side_effect = [
        MagicMock(id="sbx_1"),
        MagicMock(id="sbx_2"),
    ]
    client.sandboxes.exec.return_value = ExecResult(
        exit_code=0, stdout="", stderr="", duration_ms=1
    )
    tool = SandcoveryExecTool(persistent=True, ttl_seconds=60)

    tool.run(command="a")
    tool._persistent_created_at = time.monotonic() - 61
    tool.run(command="b")

    assert client.sandboxes.create.call_count == 2
    assert client.sandboxes.exec.call_args_list[1].args[0] == "sbx_2"
    client.sandboxes.destroy.assert_not_called()


def test_persistent_timestamps_sandbox_before_create_returns(client):
    clock = [1000.0]

    def slow_create(**_kwargs):
        clock[0] = 5000.0
        return MagicMock(id="sbx_1")

    client.sandboxes.create.side_effect = slow_create
    tool = SandcoveryExecTool(persistent=True, ttl_seconds=60)

    with patch(
        "crewai_tools.tools.sandcovery_sandbox_tool.sandcovery_base_tool.time.monotonic",
        side_effect=lambda: clock[0],
    ):
        sandbox_id, should_destroy = tool._acquire_sandbox()

    assert (sandbox_id, should_destroy) == ("sbx_1", False)
    assert tool._persistent_created_at == 1000.0


def test_persistent_recreates_at_exact_ttl_boundary(client):
    client.sandboxes.create.side_effect = [
        MagicMock(id="sbx_1"),
        MagicMock(id="sbx_2"),
    ]
    client.sandboxes.exec.return_value = ExecResult(
        exit_code=0, stdout="", stderr="", duration_ms=1
    )
    tool = SandcoveryExecTool(persistent=True, ttl_seconds=60)
    tool.run(command="a")
    tool._persistent_created_at = 1000.0

    with patch(
        "crewai_tools.tools.sandcovery_sandbox_tool.sandcovery_base_tool.time.monotonic",
        return_value=1059.999,
    ):
        tool.run(command="b")
    assert client.sandboxes.create.call_count == 1

    with patch(
        "crewai_tools.tools.sandcovery_sandbox_tool.sandcovery_base_tool.time.monotonic",
        return_value=1060.0,
    ):
        tool.run(command="c")
    assert client.sandboxes.create.call_count == 2
    assert client.sandboxes.exec.call_args_list[-1].args[0] == "sbx_2"


def test_persistent_registers_atexit_handler_once(client):
    client.sandboxes.exec.return_value = ExecResult(
        exit_code=0, stdout="", stderr="", duration_ms=1
    )
    tool = SandcoveryExecTool(persistent=True)

    with patch(
        "crewai_tools.tools.sandcovery_sandbox_tool.sandcovery_base_tool.atexit.register"
    ) as register:
        tool.run(command="a")
        tool.close()
        tool.run(command="b")

    register.assert_called_once_with(tool.close)


def test_attached_sandbox_is_never_created_or_destroyed(client):
    client.sandboxes.exec.return_value = ExecResult(
        exit_code=0, stdout="", stderr="", duration_ms=1
    )
    tool = SandcoveryExecTool(sandbox_id="sbx_own")

    tool.run(command="ls")
    tool.close()

    client.sandboxes.create.assert_not_called()
    client.sandboxes.destroy.assert_not_called()
    assert client.sandboxes.exec.call_args.args[0] == "sbx_own"


def test_file_write_and_read_text(client):
    tool = SandcoveryFileTool(sandbox_id="sbx_own")
    client.sandboxes.read_file.return_value = b"hello"

    written = tool.run(action="write", path="/tmp/a/b.txt", content="hello")
    read = tool.run(action="read", path="/tmp/a/b.txt")

    client.sandboxes.write_file.assert_called_once_with("sbx_own", "/tmp/a/b.txt", b"hello")
    assert written == {"status": "written", "path": "/tmp/a/b.txt", "bytes": 5}
    assert read == {"path": "/tmp/a/b.txt", "encoding": "utf-8", "content": "hello"}


def test_file_binary_write_rejects_invalid_base64(client):
    tool = SandcoveryFileTool(sandbox_id="sbx_own")

    with pytest.raises(ValueError):
        tool._run(action="write", path="/tmp/x.bin", content="!!!", binary=True)

    client.sandboxes.write_file.assert_not_called()


def test_file_binary_write_accepts_wrapped_base64(client):
    tool = SandcoveryFileTool(sandbox_id="sbx_own")
    data = bytes([0, 255, 1])
    encoded = base64.b64encode(data).decode()
    wrapped = f"{encoded[:2]}\n{encoded[2:]} \n"

    tool._run(action="write", path="/tmp/x.bin", content=wrapped, binary=True)

    client.sandboxes.write_file.assert_called_once_with("sbx_own", "/tmp/x.bin", data)


def test_file_binary_round_trip(client):
    tool = SandcoveryFileTool(sandbox_id="sbx_own")
    data = bytes([0, 255, 1])
    client.sandboxes.read_file.return_value = data

    tool.run(action="write", path="/tmp/x.bin", content=base64.b64encode(data).decode(), binary=True)
    read = tool.run(action="read", path="/tmp/x.bin")

    client.sandboxes.write_file.assert_called_once_with("sbx_own", "/tmp/x.bin", data)
    assert read["encoding"] == "base64"
    assert base64.b64decode(read["content"]) == data


def test_file_list_and_delete(client):
    tool = SandcoveryFileTool(sandbox_id="sbx_own")
    client.sandboxes.list_files.return_value = FileList(
        path="/tmp",
        entries=[
            FileEntry(name="a.txt", path="/tmp/a.txt", type="file", size_bytes=3, modified_at=None)
        ],
    )

    listed = tool.run(action="list", path="/tmp")
    deleted = tool.run(action="delete", path="/tmp/a.txt")

    assert listed == {
        "path": "/tmp",
        "entries": [{"name": "a.txt", "path": "/tmp/a.txt", "type": "file", "size_bytes": 3}],
    }
    assert deleted == {"status": "deleted", "path": "/tmp/a.txt"}
    assert client.sandboxes.delete_file.call_args_list == [call("sbx_own", "/tmp/a.txt")]
