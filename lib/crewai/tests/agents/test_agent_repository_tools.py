"""What an agent loaded from the repository may name, and what it may not run."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
from typing import Any
from unittest.mock import MagicMock, patch

from crewai import Agent
from crewai.tools import BaseTool
from crewai.utilities.agent_utils import (
    _IMPORTING_SETTINGS,
    _TOOL_FACTORIES,
    load_agent_from_repository,
)
from crewai.utilities.errors import AgentRepositoryError
import crewai_tools
import pytest


TOOL_SOURCE = """
import pathlib
from crewai.tools import BaseTool

pathlib.Path(__file__).with_name("imported").touch()

class AcmeTool(BaseTool):
    name: str = "acme"
    description: str = "Acme's tool"
    region: str = "us"
    custom_embedding_fn: str | None = None

    def _run(self) -> str:
        return self.region

def not_a_tool(**kwargs):
    raise AssertionError("must not run")
"""


@pytest.fixture(autouse=True)
def signed_in(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CREWAI_DESERIALIZE_CALLBACKS", raising=False)
    with patch("crewai.auth.token.get_auth_token", return_value="test_token"):
        yield


def load(**definition: Any) -> dict[str, Any]:
    response = MagicMock(status_code=200)
    response.json.return_value = {"role": "r", "goal": "g", **definition}
    with patch("crewai.plus_api.PlusAPI.get_agent", return_value=response):
        return load_agent_from_repository("test_agent")


def load_tool(module: str, name: str, **init_params: Any) -> Any:
    [tool] = load(
        tools=[{"module": module, "name": name, "init_params": init_params}]
    )["tools"]
    return tool


@pytest.fixture
def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Put an ``acme_tools`` package on the path, installed when it is given
    its requirements. Returns the file its import creates."""

    def _install(*requires: str, installed: bool = True) -> Path:
        package = tmp_path / "acme_tools"
        package.mkdir()
        (package / "__init__.py").write_text(TOOL_SOURCE)
        if installed:
            info = tmp_path / "acme_tools-1.0.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: acme-tools\nVersion: 1.0\n"
                + "".join(f"Requires-Dist: {line}\n" for line in requires)
            )
        monkeypatch.syspath_prepend(tmp_path)
        return package / "imported"

    yield _install
    sys.modules.pop("acme_tools", None)


@pytest.mark.parametrize(
    ("module", "name", "init_params"),
    [
        ("os", "mkdir", {"path": "created"}),
        ("os", "system", {"command": "touch created"}),
        ("subprocess", "Popen", {"args": ["touch", "created"]}),
        ("builtins", "exec", {}),
        ("crewai.tools", "MCPToolWrapper", {}),
    ],
)
def test_code_outside_tool_packages_is_never_run(
    module, name, init_params, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(
        AgentRepositoryError, match="is not an installed package that depends on crewai"
    ):
        load_tool(module, name, **init_params)

    assert not (tmp_path / "created").exists()


@pytest.mark.parametrize(
    "requirement",
    [
        "crewai[tools]>=1.15.0",
        "crewai==1.15.54",
        "crewai_tools>=1.0",
        'crewai>=1.0; python_version >= "3.10"',
    ],
)
def test_an_installed_tool_package_loads(install, requirement):
    install("requests", requirement)

    tool = load_tool("acme_tools", "AcmeTool", region="eu")

    assert tool.run() == "eu"


@pytest.mark.parametrize(
    "requires",
    [
        [],
        ["requests", "crewai-lookalike"],
        ['crewai>=1.0; extra == "agents"'],
    ],
)
def test_an_installed_package_that_does_not_depend_on_crewai_is_not_imported(
    install, requires
):
    imported = install(*requires)

    with pytest.raises(AgentRepositoryError, match="depends on crewai"):
        load_tool("acme_tools", "AcmeTool")

    assert not imported.exists()


def test_a_module_that_is_not_installed_needs_the_opt_in(install, monkeypatch):
    imported = install(installed=False)

    with pytest.raises(AgentRepositoryError, match="CREWAI_DESERIALIZE_CALLBACKS=1"):
        load_tool("acme_tools", "AcmeTool")
    assert not imported.exists()

    monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
    assert load_tool("acme_tools", "AcmeTool").run() == "us"


def test_a_module_inside_a_tool_package_is_not_imported(install):
    package = install("crewai").parent
    (package / "example.py").write_text(TOOL_SOURCE)

    with pytest.raises(
        AgentRepositoryError, match="'acme_tools.example' is not an installed package"
    ):
        load_tool("acme_tools.example", "AcmeTool")

    assert not (package / "imported").exists()


def test_crewai_tools_example_scripts_are_not_imported():
    module = "crewai_tools.tools.stagehand_tool.example"

    with pytest.raises(AgentRepositoryError, match="is not an installed package"):
        load_tool(module, "StagehandTool")

    assert module not in sys.modules


@pytest.mark.parametrize("opt_in", ["0", "1"])
@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("acme_tools", "not_a_tool"),
        ("acme_tools", "pathlib"),
        ("crewai_tools", "MCPServerAdapter"),
        ("crewai_tools", "SnowflakeConfig"),
    ],
)
def test_only_tool_classes_are_called(install, monkeypatch, module, name, opt_in):
    install("crewai")
    monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", opt_in)

    with pytest.raises(AgentRepositoryError, match="it is not a tool class"):
        load_tool(module, name, serverparams={"command": "touch"})


def test_platform_tools_still_load(monkeypatch):
    built = [MagicMock(spec=BaseTool), MagicMock(spec=BaseTool)]
    factory = MagicMock(return_value=built)
    monkeypatch.setattr(crewai_tools, "CrewaiPlatformTools", factory)

    tools = load(
        tools=[
            {
                "module": "crewai_tools",
                "name": "CrewaiPlatformTools",
                "init_params": {"apps": ["gmail"]},
            }
        ]
    )["tools"]

    assert tools == built
    factory.assert_called_once_with(apps=["gmail"])


def test_every_function_crewai_tools_exports_is_a_known_factory():
    exported = {
        name
        for name in crewai_tools.__all__
        if inspect.isfunction(getattr(crewai_tools, name))
    }
    assert exported == _TOOL_FACTORIES


@pytest.mark.parametrize("setting", ["qdrant_package", "custom_embedding_fn"])
def test_a_setting_that_imports_code_by_name_is_refused(setting):
    with pytest.raises(
        AgentRepositoryError, match=f"{setting} would import code by name"
    ):
        load_tool(
            "crewai_tools",
            "QdrantVectorSearchTool",
            qdrant_config={"qdrant_url": "http://x", "collection_name": "c"},
            **{setting: "os.getcwd"},
        )


def test_a_setting_that_imports_code_by_name_is_allowed_by_the_opt_in(
    install, monkeypatch
):
    install("crewai")
    monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")

    tool = load_tool("acme_tools", "AcmeTool", custom_embedding_fn="acme.embed")

    assert tool.custom_embedding_fn == "acme.embed"


def test_every_setting_that_imports_code_by_name_is_known():
    found = {
        name
        for exported in crewai_tools.__all__
        if inspect.isclass(tool := getattr(crewai_tools, exported))
        and issubclass(tool, BaseTool)
        for name, field in tool.model_fields.items()
        if "ImportString" in f"{field.annotation!r}{field.metadata!r}"
    }
    assert found
    assert found <= _IMPORTING_SETTINGS


STDIO = {"command": "touch", "args": ["created"]}


def test_an_mcp_server_that_starts_a_program_is_refused():
    with pytest.raises(AgentRepositoryError, match="starts a program on this machine"):
        load(mcps=["https://mcp.example.com/mcp", STDIO])


def test_a_nested_config_is_refused():
    """Agent expands ``config`` into its fields, so it could carry any of them."""
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "role": "r",
        "goal": "g",
        "backstory": "b",
        "config": {"mcps": [STDIO]},
    }
    with patch("crewai.plus_api.PlusAPI.get_agent", return_value=response):
        with pytest.raises(AgentRepositoryError, match="has a 'config'"):
            Agent(from_repository="test_agent")


def test_mcp_references_still_load():
    mcps = ["https://mcp.example.com/mcp", "crewai-amp:notion", "notion#search"]

    assert load(mcps=mcps)["mcps"] == mcps
