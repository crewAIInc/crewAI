from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from threading import Event
from unittest.mock import Mock

import pytest

from crewai.tools.base_tool import never_cached
from crewai_tools import AmberSandboxTool
from crewai_tools.tools.amber_sandbox_tool import amber_sandbox_tool


amber_sdk = pytest.importorskip("amber_sdk", reason="crewai-tools[amber]")


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    sandbox = Mock(spec=amber_sdk.Sandbox)
    sandbox.exec.return_value = amber_sdk.ExecResult(exit_code=0, stdout=b"ok\n")
    sandbox.download_bytes.return_value = b"read text"
    sandbox.upload_bytes.return_value = amber_sdk.CopyResult("/tmp/test", 0, "digest")
    client = Mock(spec=amber_sdk.AmberClient)
    client.create.return_value = sandbox
    client.sandbox_handle.return_value = sandbox
    factory = Mock(return_value=client)
    monkeypatch.setattr(amber_sdk, "AmberClient", factory)
    return factory, client, sandbox


def test_lazy_public_import() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from crewai_tools import AmberSandboxTool; "
            "from crewai_tools import tools; "
            "assert tools.AmberSandboxTool is AmberSandboxTool; "
            "AmberSandboxTool(); assert 'amber_sdk' not in sys.modules",
        ],
        check=True,
        timeout=30,
    )


def test_missing_sdk_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "amber_sdk", None)
    tool = AmberSandboxTool()
    with pytest.raises(ImportError, match=r"uv add amber-sandbox.*crewai-tools\[amber\]"):
        tool.run(action="shell", command="true")
    tool.close()


def test_missing_cloudpickle_fails_before_allocating(
    monkeypatch: pytest.MonkeyPatch, sdk: tuple[Mock, Mock, Mock]
) -> None:
    factory, client, _ = sdk
    monkeypatch.setattr(
        amber_sandbox_tool, "files", Mock(side_effect=ModuleNotFoundError("cloudpickle"))
    )
    with AmberSandboxTool() as tool:
        with pytest.raises(ImportError, match="Python state requires cloudpickle"):
            tool.run(action="python", code="print(1)")
    factory.assert_not_called()
    client.create.assert_not_called()


def test_creates_once_reuses_and_deletes_owned_sandbox(sdk: tuple[Mock, Mock, Mock]) -> None:
    factory, client, sandbox = sdk
    with AmberSandboxTool(api_key="test-token", ttl_seconds=120, timeout=10) as tool:
        factory.assert_not_called()
        assert "test-token" not in repr(tool)
        assert "api_key" not in tool.model_dump()
        assert never_cached(tool)
        assert tool.run(action="shell", command="printf 'x; y'") == {
            "exit_code": 0,
            "stdout": "ok\n",
            "stderr": "",
            "timed_out": False,
        }
        sandbox.exec.assert_called_once_with(
            ["sh", "-c", "printf 'x; y'"], timeout=10
        )
        assert tool.run(action="write_file", path="/tmp/a; b", content="") == {
            "bytes_written": 0
        }
        sandbox.upload_bytes.assert_called_once_with("/tmp/a; b", b"")
        assert tool.run(action="read_file", path="/tmp/a; b") == {
            "content": "read text"
        }
        sandbox.download_bytes.assert_called_once_with("/tmp/a; b")
        factory.assert_called_once_with(api_key="test-token", browser_login=False)
        client.create.assert_called_once_with(
            size="mu", network="none", template=None, ttl_seconds=120
        )

    tool.close()
    sandbox.delete.assert_called_once()
    client.close.assert_called_once()
    with pytest.raises(RuntimeError, match="tool is closed"):
        tool.run(action="shell", command="true")


def test_forwards_create_options(sdk: tuple[Mock, Mock, Mock]) -> None:
    _, client, _ = sdk
    with AmberSandboxTool(network="public", size="m", template="ubuntu-24-04") as tool:
        tool.run(action="shell", command="true")
    client.create.assert_called_once_with(
        size="m", network="public", template="ubuntu-24-04", ttl_seconds=3600
    )


@pytest.mark.parametrize("timeout", [True, "60"])
def test_timeout_rejects_coercion(timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout"):
        AmberSandboxTool.model_validate({"timeout": timeout})


def test_hosted_api_key_is_required() -> None:
    [env_var] = AmberSandboxTool().env_vars
    assert env_var.name == "AMBER_API_KEY"
    assert env_var.required is True


def test_attached_sandbox_remains_available(sdk: tuple[Mock, Mock, Mock]) -> None:
    _, client, sandbox = sdk
    with AmberSandboxTool(sandbox_id="box_abcdefghijklmnop") as tool:
        tool.run(action="python", code="x = 1")
        client.sandbox_handle.assert_called_once_with("box_abcdefghijklmnop")
        sandbox_location = sandbox.exec.call_args.args[0][-1]
        assert sandbox_location.startswith("/tmp/crewai-amber-")
        tool.sandbox_id = None

    client.create.assert_not_called()
    sandbox.delete.assert_not_called()
    sandbox.exec.assert_called_with(
        ["rm", "-rf", sandbox_location], timeout=60.0, check=True
    )
    client.close.assert_called_once()


@pytest.mark.parametrize("attached", [False, True], ids=["owned", "attached"])
def test_close_releases_client_when_sandbox_is_already_gone(
    sdk: tuple[Mock, Mock, Mock], attached: bool
) -> None:
    _, client, sandbox = sdk
    tool = AmberSandboxTool(sandbox_id="box_abcdefghijklmnop" if attached else None)
    tool.run(action="python", code="x = 1")

    cleanup = sandbox.exec if attached else sandbox.delete
    calls_before_close = cleanup.call_count
    cleanup.side_effect = amber_sdk.AmberNotFoundError(
        status=404, code="not_found", message="Sandbox is gone"
    )

    tool.close()
    tool.close()

    assert cleanup.call_count == calls_before_close + 1
    client.close.assert_called_once()
    if attached:
        sandbox.delete.assert_not_called()


def test_crewai_structured_tool_invokes_the_same_sandbox(
    sdk: tuple[Mock, Mock, Mock],
) -> None:
    _, client, sandbox = sdk
    with AmberSandboxTool() as tool:
        structured = tool.to_structured_tool()
        result = structured.invoke({"action": "shell", "command": "echo hello"})
        assert result["stdout"] == "ok\n"
        assert structured.invoke({"action": "read_file", "path": "/tmp/output"}) == {
            "content": "read text"
        }
    client.create.assert_called_once()
    sandbox.delete.assert_called_once()


@pytest.mark.parametrize(
    "args",
    [
        {"action": "python"},
        {"action": "shell", "command": " "},
        {"action": "read_file", "path": "relative.txt"},
        {"action": "read_file", "path": "/tmp/bad\0path"},
        {"action": "write_file", "path": "/tmp/file"},
        {"action": "unknown"},
    ],
)
def test_validates_before_creating_a_client(
    sdk: tuple[Mock, Mock, Mock], args: dict[str, str]
) -> None:
    factory, _, _ = sdk
    with pytest.raises(ValueError):
        AmberSandboxTool().run(**args)
    factory.assert_not_called()


def test_python_preserves_state_and_does_not_run_failed_cells_again(
    sdk: tuple[Mock, Mock, Mock], tmp_path: Path
) -> None:
    pytest.importorskip("cloudpickle", reason="crewai-tools[amber]")
    _, _, sandbox = sdk
    state_dir = tmp_path / "state"

    def exec_guest(argv: list[str], *, stdin: str | None = None, **kwargs: object) -> amber_sdk.ExecResult:
        if argv[0] == "mkdir":
            state_dir.mkdir()
            return amber_sdk.ExecResult(exit_code=0)
        assert argv[:2] == ["python3", "-c"]
        assert stdin is not None
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", argv[2], str(state_dir)],
            input=stdin.encode(),
            cwd=tmp_path,
            capture_output=True,
            check=False,
            timeout=10,
        )
        return amber_sdk.ExecResult(result.returncode, result.stdout, result.stderr)

    def upload_guest(path: str, contents: bytes, *, mode: int) -> None:
        assert mode == 0o600
        (state_dir / Path(path).name).write_bytes(contents)

    sandbox.exec.side_effect = exec_guest
    sandbox.upload_bytes.side_effect = upload_guest
    with AmberSandboxTool() as tool:
        assert tool.run(
            action="python", code="import math\nvalues = [9]\ndef answer(): return math.sqrt(values[0])"
        )["exit_code"] == 0
        assert tool.run(action="python", code="print(answer())")["stdout"] == "3.0\n"
        assert tool.run(action="python", code="values = [16]\nprint(answer())")["stdout"] == "4.0\n"
        assert tool.run(action="python", code="print(answer())")["stdout"] == "4.0\n"
        failed = tool.run(action="python", code="values.clear()\nraise ValueError('cell failed')")
        assert failed["exit_code"] == 1
        assert "cell failed" in failed["stderr"]
        assert tool.run(action="python", code="print(values)")["stdout"] == "[16]\n"
        failed_save = tool.run(action="python", code="from threading import Lock\nhandle = Lock()")
        assert "Python state could not be saved" in failed_save["stderr"]
        assert tool.run(action="python", code="print('handle' in globals())")["stdout"] == "False\n"
    sandbox.upload_bytes.assert_called_once()


def test_no_raw_sdk_error_exposure_and_cleanup_is_retryable(sdk: tuple[Mock, Mock, Mock]) -> None:
    _, client, sandbox = sdk
    private_error = "token and host details"
    sandbox.exec.side_effect = amber_sdk.AmberError(private_error)
    sandbox.delete.side_effect = [amber_sdk.AmberError(private_error), None]
    tool = AmberSandboxTool()

    with pytest.raises(RuntimeError, match="sandbox shell operation failed") as run_error:
        tool.run(action="shell", command="true")
    assert private_error not in str(run_error.value)

    with pytest.raises(RuntimeError, match=r"Call close\(\) again") as cleanup_error:
        tool.close()
    assert private_error not in str(cleanup_error.value)
    client.close.assert_not_called()
    tool.close()
    assert sandbox.delete.call_count == 2
    client.close.assert_called_once()


def test_shell_timeout_keeps_verified_result(sdk: tuple[Mock, Mock, Mock]) -> None:
    _, _, sandbox = sdk
    sandbox.exec.return_value = amber_sdk.ExecResult(
        exit_code=None, timed_out=True, stderr=b"timed out"
    )
    with AmberSandboxTool() as tool:
        assert tool.run(action="shell", command="long-command") == {
            "exit_code": 124,
            "stdout": "",
            "stderr": "timed out",
            "timed_out": True,
        }


def test_close_waits_for_an_in_flight_call_and_runs_once(sdk: tuple[Mock, Mock, Mock]) -> None:
    _, client, sandbox = sdk
    entered = Event()
    release = Event()
    closing = Event()
    tool = AmberSandboxTool()

    def exec_guest(*args: object, **kwargs: object) -> amber_sdk.ExecResult:
        entered.set()
        assert release.wait(5)
        return amber_sdk.ExecResult(exit_code=0)

    def close_tool() -> None:
        closing.set()
        tool.close()

    sandbox.exec.side_effect = exec_guest
    with ThreadPoolExecutor(max_workers=3) as executor:
        run = executor.submit(tool.run, action="shell", command="true")
        try:
            assert entered.wait(5)
            first_close = executor.submit(close_tool)
            assert closing.wait(5)
            second_close = executor.submit(tool.close)
            sandbox.delete.assert_not_called()
        finally:
            release.set()
        assert run.result(timeout=5)["exit_code"] == 0
        first_close.result(timeout=5)
        second_close.result(timeout=5)
    sandbox.delete.assert_called_once()
    client.close.assert_called_once()
