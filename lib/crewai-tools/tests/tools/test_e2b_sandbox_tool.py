from collections.abc import Iterator
from unittest.mock import Mock, patch

import pytest


e2b = pytest.importorskip("e2b")

from crewai_tools import __version__
from crewai_tools.tools.e2b_sandbox_tool import E2BExecTool, E2BPythonTool


pytestmark = pytest.mark.skipif(
    not hasattr(e2b.ConnectionConfig, "set_integration"),
    reason="e2b < 2.32.0 has no integration tag",
)


@pytest.fixture(autouse=True)
def no_integration() -> Iterator[None]:
    e2b.ConnectionConfig.set_integration(None)
    yield
    e2b.ConnectionConfig.set_integration(None)


def acquire(tool_cls: type[E2BExecTool] | type[E2BPythonTool]) -> list[str]:
    with patch.object(tool_cls, "_import_sandbox_class", return_value=Mock()):
        tool_cls(api_key="offline-key")._acquire_sandbox()
    return e2b.ConnectionConfig().headers["User-Agent"].split()


@pytest.mark.parametrize("tool_cls", [E2BExecTool, E2BPythonTool])
def test_sandbox_requests_carry_crewai_tools_tag(tool_cls):
    assert acquire(tool_cls)[1:] == [f"crewai-tools/{__version__}"]


@pytest.mark.parametrize("tool_cls", [E2BExecTool, E2BPythonTool])
def test_existing_integration_tag_is_kept(tool_cls):
    e2b.ConnectionConfig.set_integration("host-app/1.0")

    assert acquire(tool_cls)[1:] == ["host-app/1.0"]
