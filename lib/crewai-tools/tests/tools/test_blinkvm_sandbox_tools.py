import base64
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from crewai_tools import BlinkVMExecTool, BlinkVMFileTool, BlinkVMPythonTool
from crewai_tools.tools.blinkvm_sandbox_tool import BlinkVMBaseTool


blinkvm = pytest.importorskip("blinkvm")


@pytest.fixture
def sandbox_cls(monkeypatch):
    """Patch the SDK's Sandbox class with a mock; no network calls are made."""
    sandbox = MagicMock(name="sandbox")
    sandbox.sandbox_id = "sbx-test"
    cls = MagicMock(name="Sandbox")
    cls.create.return_value = sandbox
    cls.connect.return_value = sandbox
    monkeypatch.setattr(
        BlinkVMBaseTool, "_import_sandbox_class", classmethod(lambda _: cls)
    )
    monkeypatch.setenv("BLINK_SANDBOX_API_KEY", "test-key")
    monkeypatch.delenv("BLINK_SANDBOX_URL", raising=False)
    return cls


def test_ephemeral_creates_and_kills_per_call(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    sandbox.commands.run.return_value = SimpleNamespace(
        exit_code=0, stdout="hi\n", stderr="", error=None
    )

    tool = BlinkVMExecTool()
    first = tool.run(command="echo hi")
    tool.run(command="echo hi")

    assert first == {"exit_code": 0, "stdout": "hi\n", "stderr": "", "error": None}
    assert sandbox_cls.create.call_count == 2
    assert sandbox.kill.call_count == 2
    sandbox_cls.create.assert_called_with(api_key="test-key", timeout=300)


def test_persistent_reuses_one_sandbox_until_close(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    sandbox.commands.run.return_value = SimpleNamespace(
        exit_code=0, stdout="", stderr="", error=None
    )

    tool = BlinkVMExecTool(persistent=True)
    tool.run(command="true")
    tool.run(command="true")

    sandbox_cls.create.assert_called_once()
    sandbox.kill.assert_not_called()
    tool.close()
    sandbox.kill.assert_called_once()


def test_attach_never_kills(sandbox_cls):
    sandbox = sandbox_cls.connect.return_value
    sandbox.commands.run.return_value = SimpleNamespace(
        exit_code=0, stdout="", stderr="", error=None
    )

    BlinkVMExecTool(sandbox_id="sbx-existing", sandbox_timeout=60).run(command="ls")

    sandbox_cls.connect.assert_called_once_with(
        "sbx-existing", api_key="test-key", timeout=60
    )
    sandbox_cls.create.assert_not_called()
    sandbox.kill.assert_not_called()


def test_create_kwargs_pass_options(sandbox_cls):
    sandbox_cls.create.return_value.commands.run.return_value = SimpleNamespace(
        exit_code=0, stdout="", stderr="", error=None
    )

    BlinkVMExecTool(
        api_key="explicit",
        api_url="https://api.example.test",
        template="my-template",
        envs={"A": "1"},
        metadata={"owner": "crew"},
    ).run(command="true")

    sandbox_cls.create.assert_called_once_with(
        api_key="explicit",
        api_url="https://api.example.test",
        timeout=300,
        template="my-template",
        envs={"A": "1"},
        metadata={"owner": "crew"},
    )


def test_exec_returns_nonzero_exit_instead_of_raising(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    sandbox.commands.run.side_effect = blinkvm.CommandExitException(
        stdout="", stderr="boom\n", exit_code=3
    )

    result = BlinkVMExecTool().run(
        command="exit 3", cwd="/tmp", envs={"X": "1"}, timeout=5
    )

    assert result["exit_code"] == 3
    assert result["stderr"] == "boom\n"
    sandbox.commands.run.assert_called_once_with(
        "exit 3", cwd="/tmp", envs={"X": "1"}, timeout=5
    )
    sandbox.kill.assert_called_once()


def test_file_read_text_and_binary(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    tool = BlinkVMFileTool()

    sandbox.files.read.return_value = b"hello"
    assert tool.run(action="read", path="/home/user/a.txt") == {
        "path": "/home/user/a.txt",
        "encoding": "utf-8",
        "content": "hello",
    }

    sandbox.files.read.return_value = b"\xff\x00"
    result = tool.run(action="read", path="/home/user/b.bin")
    assert result["encoding"] == "base64"
    assert base64.b64decode(result["content"]) == b"\xff\x00"


def test_file_write_and_append(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    tool = BlinkVMFileTool()

    assert tool.run(action="write", path="/home/user/d/a.txt", content="ab") == {
        "status": "written",
        "path": "/home/user/d/a.txt",
        "bytes": 2,
    }
    sandbox.files.make_dir.assert_called_with("/home/user/d")
    sandbox.files.write.assert_called_with("/home/user/d/a.txt", "ab")

    sandbox.files.read.return_value = b"ab"
    result = tool.run(action="append", path="/home/user/d/a.txt", content="c")
    assert result["total_bytes"] == 3
    sandbox.files.write.assert_called_with("/home/user/d/a.txt", b"abc")


def test_file_list_serializes_entries(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    sandbox.files.list.return_value = [
        blinkvm.EntryInfo(name="a.txt", type=blinkvm.FileType.FILE, path="/d/a.txt", size=2)
    ]

    result = BlinkVMFileTool().run(action="list", path="/d", depth=2)

    sandbox.files.list.assert_called_once_with("/d", depth=2)
    assert result["entries"][0]["name"] == "a.txt"
    assert result["entries"][0]["type"] == "file"
    assert result["entries"][0]["size"] == 2


def test_file_append_requires_content():
    with pytest.raises(ValueError, match="requires 'content'"):
        BlinkVMFileTool().args_schema(action="append", path="/x")


def test_python_tool_uses_code_interpreter_template(sandbox_cls):
    sandbox = sandbox_cls.create.return_value
    execution = blinkvm.Execution()
    execution.results.append(blinkvm.Result({"text": "42", "is_main_result": True}))
    execution.logs.stdout.append("hi\n")
    sandbox.run_code.return_value = execution

    result = BlinkVMPythonTool().run(code="print('hi')\n41 + 1", language="python")

    assert sandbox_cls.create.call_args.kwargs["template"] == "code-interpreter-v1"
    sandbox.run_code.assert_called_once_with("print('hi')\n41 + 1", language="python")
    assert result["text"] == "42"
    assert result["stdout"] == ["hi\n"]
    assert result["error"] is None
    assert result["results"][0]["is_main_result"] is True


def test_python_tool_reports_errors(sandbox_cls):
    execution = blinkvm.Execution()
    execution.error = blinkvm.ExecutionError(
        name="ZeroDivisionError", value="division by zero", traceback="tb"
    )
    sandbox_cls.create.return_value.run_code.return_value = execution

    result = BlinkVMPythonTool(template="custom").run(code="1/0")

    assert sandbox_cls.create.call_args.kwargs["template"] == "custom"
    assert result["error"] == {
        "name": "ZeroDivisionError",
        "value": "division by zero",
        "traceback": "tb",
    }


def test_api_key_is_not_in_repr(monkeypatch):
    monkeypatch.setenv("BLINK_SANDBOX_API_KEY", "secret-value")
    tool = BlinkVMExecTool()
    assert tool.api_key is not None
    assert "secret-value" not in repr(tool)
