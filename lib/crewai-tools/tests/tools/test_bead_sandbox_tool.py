from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from crewai_tools import BeadExecTool, BeadFileTool
from crewai_tools.tools.bead_sandbox_tool.bead_sandbox_tool import BeadBaseTool


@pytest.fixture
def sandbox_sdk(monkeypatch):
    sandbox = Mock()
    sandbox.commands.run.return_value = SimpleNamespace(
        exit_code=0, stdout="hello\n", stderr="", error=None
    )
    sdk = Mock()
    sdk.create.return_value = sandbox
    sdk.connect.return_value = sandbox
    monkeypatch.setattr(BeadBaseTool, "_import_sandbox_class", lambda self: sdk)
    return sdk, sandbox


def test_exec_uses_bead_and_cleans_up_ephemeral_sandbox(monkeypatch, sandbox_sdk):
    sdk, sandbox = sandbox_sdk
    monkeypatch.setenv("BEAD_API_KEY", "bead-test-key")
    monkeypatch.setenv("E2B_DOMAIN", "e2b.app")
    monkeypatch.setenv("E2B_API_URL", "https://api.e2b.app")

    result = BeadExecTool().run(command="printf 'hello\\n'")

    assert result["stdout"] == "hello\n"
    assert sdk.create.call_args.kwargs == {
        "api_key": "bead-test-key",
        "domain": "bead.run",
        "api_url": "https://api.bead.run",
        "debug": False,
        "timeout": 300,
        "template": "base",
    }
    sandbox.kill.assert_called_once()


def test_file_append_to_existing_sandbox_preserves_bytes(sandbox_sdk):
    sdk, sandbox = sandbox_sdk
    sandbox.files.read.return_value = bytearray(b"first")
    tool = BeadFileTool(api_key="bead-test-key", sandbox_id="owned-sandbox")

    result = tool.run(action="append", path="/tmp/example", content=" second")

    assert result["total_bytes"] == 12
    sandbox.files.write.assert_called_once_with("/tmp/example", b"first second")
    assert sdk.connect.call_args.args == ("owned-sandbox",)
    sdk.create.assert_not_called()
    sandbox.kill.assert_not_called()


def test_missing_bead_key_does_not_use_e2b_key(monkeypatch, sandbox_sdk):
    sdk, _ = sandbox_sdk
    monkeypatch.delenv("BEAD_API_KEY", raising=False)
    monkeypatch.setenv("E2B_API_KEY", "e2b-test-key")

    with pytest.raises(ValueError, match="Set BEAD_API_KEY"):
        BeadExecTool().run(command="true")

    sdk.create.assert_not_called()


def test_sandbox_url_override_is_rejected(monkeypatch, sandbox_sdk):
    sdk, _ = sandbox_sdk
    monkeypatch.setenv("E2B_SANDBOX_URL", "https://elsewhere.invalid")

    with pytest.raises(ValueError, match="Unset E2B_SANDBOX_URL"):
        BeadFileTool(api_key="bead-test-key").run(action="read", path="/tmp/example")

    sdk.create.assert_not_called()
