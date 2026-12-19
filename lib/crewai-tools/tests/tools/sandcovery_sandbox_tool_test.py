import base64
import os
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
