"""Credentials of tools and MCP servers stay out of checkpoint files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import warnings

from pydantic import BaseModel, Field, SecretStr, model_validator
import pytest

from crewai import Agent, CheckpointConfig, Crew, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.llms.base_llm import BaseLLM
from crewai.mcp.config import MCPServerHTTP, MCPServerSSE, MCPServerStdio
from crewai.state.runtime import RuntimeState
from crewai.tools import BaseTool
from crewai.tools.base_tool import save_tool
from crewai.utilities.saved_credentials import restore_credentials, save_credentials


class Login(BaseModel):
    user: str = "me"
    password: str


class SearchTool(BaseTool):
    name: str = "search"
    description: str = "Search the web."
    api_key: str | None = Field(default_factory=lambda: os.getenv("SEARCH_API_KEY"))
    hidden_key: SecretStr | None = None
    headers: dict[str, str] | None = None
    login: Login | None = None
    base_url: str = "https://search.test/v1"
    limit: int = 10

    def _run(self, query: str, token: str = "") -> str:
        return f"{self.api_key}:{query}"


class StrictTool(BaseTool):
    name: str = "strict"
    description: str = "Needs its key."
    api_key: str
    limit: int = 10
    result_as_answer: bool = True

    def _run(self, query: str) -> str:
        return f"{self.api_key}:{query}"


@pytest.fixture(autouse=True)
def _fresh_runtime_state() -> None:
    """A checkpoint also saves what earlier tests left in the shared state."""
    crewai_event_bus.reset_runtime_state()


@pytest.fixture(autouse=True)
def _trusted_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
    for name in ("SEARCH_API_KEY", "STRICT_KEY", "MCP_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def _agent(**settings: Any) -> Agent:
    return Agent(role="r", goal="g", backstory="b", llm="gpt-4o-mini", **settings)


def _save(crew: Crew, folder: Path) -> tuple[str, CheckpointConfig]:
    path = RuntimeState(root=[crew]).checkpoint(str(folder))
    return Path(path.split("#")[0]).read_text(), CheckpointConfig(restore_from=path)


def _crew(agent: Agent, **task: Any) -> Crew:
    return Crew(
        agents=[agent],
        tasks=[Task(description="d", expected_output="e", agent=agent, **task)],
    )


@pytest.fixture
def openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key-from-env")


pytestmark = pytest.mark.usefixtures("openai_key")


def test_key_from_the_environment_is_saved_as_a_reference_and_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRICT_KEY", "planted-strict-key")
    agent = _agent(tools=[StrictTool(api_key="planted-strict-key")])
    text, config = _save(_crew(agent), tmp_path)

    assert "planted" not in text
    assert "${env:STRICT_KEY}" in text
    monkeypatch.setenv("STRICT_KEY", "rotated-strict-key")
    restored = Crew.from_checkpoint(config)
    for tools in (restored.agents[0].tools, restored.tasks[0].tools):
        assert isinstance(tools[0], StrictTool)
        assert tools[0].run(query="q") == "rotated-strict-key:q"


def test_key_written_in_code_is_left_out_and(
) -> None:
    tool = SearchTool(
        api_key="planted-1",
        hidden_key=SecretStr("planted-2"),
        headers={"X-Any": "planted-3", "Accept": "text/html", "X-Team": "a", "X-Key": "planted"},
        login=Login(password="planted-4"),
        base_url="https://me:planted-5@search.test/v1?api_key=planted-6&page=2",
        limit=3,
    )
    data = json.loads(
        Crew.model_validate(_crew(_agent(tools=[tool]))).model_dump_json()
    )["agents"][0]["tools"][0]

    assert "planted" not in json.dumps(data)
    assert data["limit"] == 3
    assert data["headers"] == {
        "X-Any": "${env:}",
        "Accept": "text/html",
        "X-Team": "a",
        "X-Key": "${env:}",
    }
    assert data["login"]["user"] == "me"
    # An argument that is named like a credential is not one.
    assert "token" in data["args_schema"]["properties"]


def test_optional_key_restores_unset_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crew = _crew(_agent(tools=[SearchTool(api_key="planted-key")]))
    text, config = _save(crew, tmp_path)
    assert "planted" not in text

    with pytest.warns(UserWarning, match="restored without api_key"):
        restored = Crew.from_checkpoint(config)
    assert restored.agents[0].tools[0].api_key is None

    monkeypatch.setenv("SEARCH_API_KEY", "key-from-env")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        restored = Crew.from_checkpoint(config)
    assert restored.agents[0].tools[0].api_key == "key-from-env"
    assert not [w for w in caught if "restored without" in str(w.message)]


def test_tool_that_needs_a_missing_key_does_not_block_the_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRICT_KEY", "planted-strict-key")
    agent = _agent(
        tools=[StrictTool(api_key="planted-strict-key")],
        tools_requiring_approval=["strict"],
    )
    _, config = _save(_crew(agent), tmp_path)
    monkeypatch.delenv("STRICT_KEY")

    restored = Crew.from_checkpoint(config)
    tool = restored.agents[0].tools[0]
    assert (tool.name, tool.result_as_answer) == ("strict", True)
    assert restored.agents[0].tools_requiring_approval == ["strict"]
    with pytest.raises(RuntimeError, match="does not hold its api_key"):
        tool.run(query="q")

    # The next checkpoint still holds the real tool.
    _, config = _save(restored, tmp_path / "second")
    monkeypatch.setenv("STRICT_KEY", "strict-key-again")
    again = Crew.from_checkpoint(config).agents[0].tools[0]
    assert isinstance(again, StrictTool)
    assert again.run(query="q") == "strict-key-again:q"


def test_an_untrusted_checkpoint_reads_no_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRICT_KEY", "planted-strict-key")
    key = "planted-strict-key"
    server = MCPServerHTTP(
        url=f"https://a.test?api_key={key}", headers={"Authorization": f"Bearer {key}"}
    )
    agent = _agent(tools=[StrictTool(api_key=key)], mcps=[server])
    _, config = _save(_crew(agent), tmp_path)

    monkeypatch.delenv("CREWAI_DESERIALIZE_CALLBACKS")
    with pytest.warns(UserWarning, match="CREWAI_DESERIALIZE_CALLBACKS=1"):
        restored = Crew.from_checkpoint(config).agents[0]
    assert restored.mcps == [MCPServerHTTP(url="https://a.test?api_key=", headers={})]
    with pytest.raises(RuntimeError, match="CREWAI_DESERIALIZE_CALLBACKS=1"):
        restored.tools[0].run(query="q")

    monkeypatch.setenv("CREWAI_DESERIALIZE_CALLBACKS", "1")
    restored = Crew.from_checkpoint(config).agents[0]
    assert restored.mcps == [server]
    assert restored.tools[0].run(query="q") == f"{key}:q"


def test_a_tool_that_reads_its_own_variable_needs_no_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEARCH_API_KEY", "planted-search-key")
    text, config = _save(_crew(_agent(tools=[SearchTool()])), tmp_path)
    assert "planted" not in text
    monkeypatch.delenv("CREWAI_DESERIALIZE_CALLBACKS")
    tool = Crew.from_checkpoint(config).agents[0].tools[0]
    assert tool.api_key == "planted-search-key"


def test_invalid_tool_data_without_a_missing_key_still_raises(tmp_path: Path) -> None:
    text, config = _save(_crew(_agent(tools=[SearchTool()])), tmp_path)
    path = Path(str(config.restore_from))
    path.write_text(text.replace('"limit":10', '"limit":"many"'))
    with pytest.raises(ValueError, match="limit"):
        Crew.from_checkpoint(config)


def test_invalid_setting_is_reported_even_when_a_key_is_missing(tmp_path: Path) -> None:
    text, config = _save(_crew(_agent(tools=[StrictTool(api_key="planted")])), tmp_path)
    path = Path(str(config.restore_from))
    assert '"limit":10' in text
    path.write_text(text.replace('"limit":10', '"limit":"many"'))
    with pytest.raises(ValueError, match="limit"):
        Crew.from_checkpoint(config)


class PickyTool(StrictTool):
    name: str = "picky"
    api_key: str = ""

    @model_validator(mode="after")
    def _check(self) -> PickyTool:
        if self.limit == 13:
            raise ValueError("13 is not a limit")
        if not self.api_key:
            raise ValueError("No key provided")
        return self


class ConnectingTool(StrictTool):
    name: str = "connecting"
    api_key: str = ""

    def model_post_init(self, context: Any) -> None:
        if not self.api_key:
            raise ConnectionError("cannot log in to planted-host")


@pytest.mark.parametrize(
    ("tool_class", "limit", "shown"),
    [
        (PickyTool, 10, "No key provided"),
        (PickyTool, 13, "13 is not a limit"),
        (ConnectingTool, 10, "ConnectionError"),
    ],
)
def test_the_error_of_a_tool_without_its_key_is_shown(
    tool_class: type[StrictTool], limit: int, shown: str, tmp_path: Path
) -> None:
    text, config = _save(_crew(_agent(tools=[tool_class(api_key="planted")])), tmp_path)
    Path(str(config.restore_from)).write_text(
        text.replace('"limit":10', f'"limit":{limit}')
    )
    with pytest.warns(UserWarning, match=shown) as caught:
        tool = Crew.from_checkpoint(config).agents[0].tools[0]
    assert not any("planted" in str(warning.message) for warning in caught)
    with pytest.raises(RuntimeError, match=shown) as raised:
        tool.run(query="q")
    assert raised.value.__cause__ is not None


def test_a_model_error_without_a_missing_key_still_raises(tmp_path: Path) -> None:
    crew = _crew(_agent(tools=[SearchTool(), PickyTool(api_key="planted")]))
    text, config = _save(crew, tmp_path)
    text = text.replace('"limit":10', '"limit":13').replace('"${env:}"', '"a-key"')
    Path(str(config.restore_from)).write_text(text)
    with pytest.raises(ValueError, match="13 is not a limit"):
        Crew.from_checkpoint(config)


def test_missing_password_inside_a_group(tmp_path: Path) -> None:
    tool = SearchTool(login=Login(password="planted"))
    text, config = _save(_crew(_agent(tools=[tool])), tmp_path)
    with pytest.warns(UserWarning, match="login.password"):
        restored = Crew.from_checkpoint(config)
    assert restored.agents[0].tools[0].name == "search"

    assert '"user":"me"' in text
    Path(str(config.restore_from)).write_text(text.replace('"user":"me"', '"user":[]'))
    with pytest.raises(ValueError, match="user"):
        Crew.from_checkpoint(config)


def test_text_that_looks_like_a_reference_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRICT_KEY", "planted-strict-key")
    url = "https://a.test/${env:STRICT_KEY}/$${env:STRICT_KEY}"
    agent = _agent(tools=[SearchTool(base_url=url)], mcps=[url, MCPServerHTTP(url=url)])
    _, config = _save(_crew(agent), tmp_path)
    restored = Crew.from_checkpoint(config).agents[0]
    assert restored.tools[0].base_url == url
    assert restored.mcps == [url, MCPServerHTTP(url=url)]


def test_references_are_read_only_from_a_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRICT_KEY", "planted-strict-key")
    literal = "${env:STRICT_KEY}"
    server = {"url": "https://a.test", "headers": {"Authorization": literal}}
    data = save_tool(StrictTool(api_key="x")) | {"api_key": literal}
    agent = _agent(tools=[data], mcps=[server])
    assert agent.tools[0].api_key == literal
    assert agent.mcps[0].headers == {"Authorization": literal}


def test_mcp_credentials_from_the_environment_are_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MCP_TOKEN", "planted-mcp-token")
    mcps = [
        "https://a.test/mcp?api_key=planted-mcp-token&profile=x#search",
        "notion#search",
        MCPServerHTTP(
            url="https://b.test/mcp",
            headers={"Authorization": "Bearer planted-mcp-token"},
        ),
        MCPServerSSE(url="https://c.test", headers={"X-Key": "planted-mcp-token"}),
        MCPServerStdio(
            command="npx",
            args=["-y", "server", "--header", "Authorization: Bearer planted-mcp-token"],
            env={"TOKEN": "planted-mcp-token"},
        ),
    ]
    text, config = _save(_crew(_agent(mcps=mcps)), tmp_path)

    assert "planted" not in text
    restored = Crew.from_checkpoint(config).agents[0].mcps
    assert [m if isinstance(m, str) else m.model_dump() for m in restored] == [
        # A restored SSE server is read as an HTTP one, with or without credentials.
        m
        if isinstance(m, str)
        else m.model_dump() | ({"streamable": True} if m is mcps[3] else {})
        for m in mcps
    ]


def test_mcp_credentials_written_in_code_are_left_out(
    tmp_path: Path
) -> None:
    agent = _agent(
        mcps=[
            "https://a.test/mcp?api_key=planted-1&profile=x",
            MCPServerHTTP(
                url="https://b.test/mcp", headers={"Authorization": "Bearer planted-2"}
            ),
            MCPServerStdio(
                command="run",
                args=["--token", "planted-3", "-e", "API_KEY=planted-4", "--fast"],
                env={"ANY": "planted-5"},
            ),
        ]
    )
    text, config = _save(_crew(agent), tmp_path)
    assert "planted" not in text

    with pytest.warns(UserWarning, match="headers.Authorization") as caught:
        restored = Crew.from_checkpoint(config).agents[0].mcps
    assert restored == [
        "https://a.test/mcp?api_key=&profile=x",
        MCPServerHTTP(url="https://b.test/mcp", headers={}),
        MCPServerStdio(
            command="run", args=["--token", "", "-e", "API_KEY=", "--fast"], env={}
        ),
    ]
    assert not any("planted" in str(warning.message) for warning in caught)


class KickoffLLM(BaseLLM):
    def call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        return "Thought: done\nFinal Answer: done"

    def supports_function_calling(self) -> bool:
        return False


@pytest.mark.parametrize("run", ["agent", "crew"])
def test_a_run_saves_no_credentials_in_its_events(run: str, tmp_path: Path) -> None:
    """An event keeps its own copy of the agent's tools."""
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=KickoffLLM(model="fake"),
        tools=[SearchTool(api_key="planted-1", login=Login(password="planted-2"))],
    )
    config = CheckpointConfig(location=str(tmp_path), on_events=["*"])
    if run == "agent":
        agent.checkpoint = config
        agent.kickoff("hi")
    else:
        crew = _crew(agent)
        crew.checkpoint = config
        crew.kickoff()

    files = [path.read_text() for path in tmp_path.rglob("*.json")]
    assert any("search" in text for text in files)
    assert not any("planted" in text for text in files)


def test_standalone_agent_and_direct_dumps(tmp_path: Path) -> None:
    server = MCPServerHTTP(url="https://b.test", headers={"X-Key": "planted-1"})
    agent = _agent(tools=[SearchTool(api_key="planted-2")], mcps=[server])
    path = RuntimeState(root=[agent]).checkpoint(str(tmp_path))
    assert "planted" not in Path(path.split("#")[0]).read_text()
    # The live objects keep working, and only a saved agent hides its keys.
    assert agent.tools[0].api_key == "planted-2"
    assert server.model_dump(mode="json")["headers"] == {"X-Key": "planted-1"}


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "m", "max_tokens": 100, "text_key": "body", "token": ""},
        {"url": "https://a.test/x?page=2#key", "text": "a: b=c", "n": None},
        {"schema": {"properties": {"password": {"type": "string"}}}},
        {"args": ["-y", "@scope/server", "--port", "80", "--mode=fast"]},
        {"text": "mail me@a.test: see http://a.test/b"},
        {"url": "https://a.test:80?to=me@b.test", "db": "postgresql://me@db/app"},
    ],
)
def test_other_settings_are_saved_as_they_are(settings: dict[str, Any]) -> None:
    assert save_credentials(settings) == settings
    missing: list[str] = []
    assert restore_credentials(settings, missing) == settings
    assert missing == []


def test_part_of_a_value_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHARED_PREFIX", "long-shared-prefix")
    monkeypatch.setenv("SHORT", "abc")
    saved = save_credentials(
        {"api_key": "long-shared-prefix-planted", "token": "abc", "password": "x y planted"}
    )
    assert saved == {"api_key": "${env:}", "token": "${env:}", "password": "${env:}"}


def test_a_properties_mapping_does_not_shield_its_siblings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIBLING_KEY", "key-from-the-env")
    saved = save_credentials(
        {
            "properties": {"region": "us"},
            "api_key": "key-from-the-env",
            "connection": {
                "properties": {"ssl": "true"},
                "password": "planted-password",
            },
            "schema": {
                "properties": {"password": {"type": "string"}},
                "token": "planted-token",
            },
            "credentials": {
                "properties": {"api_key": "planted-nested-key"},
                "token": "planted-credential-token",
            },
        }
    )
    assert saved == {
        "properties": {"region": "us"},
        "api_key": "${env:SIBLING_KEY}",
        "connection": {
            "properties": {"ssl": "true"},
            "password": "${env:}",
        },
        "schema": {
            "properties": {"password": {"type": "string"}},
            "token": "${env:}",
        },
        "credentials": {
            "properties": {"api_key": "${env:}"},
            "token": "${env:}",
        },
    }


@pytest.mark.parametrize(
    ("login", "saved"),
    [
        ("planted-token", "${env:}"),
        ("planted-token:", "${env:}:"),
        ("planted-token:x-oauth-basic", "${env:}:${env:}"),
        ("me:planted-password", "${env:}:${env:}"),
        ("me:from-the-env", "me:${env:URL_KEY}"),
        ("from-the-env", "${env:URL_KEY}"),
        ("from-the-env:", "${env:URL_KEY}:"),
    ],
)
def test_login_of_a_web_url(
    login: str, saved: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("URL_KEY", "from-the-env")
    url = f"https://{login}@a.test/mcp?page=2"
    agent = _agent(
        tools=[SearchTool(base_url=url)], mcps=[url, MCPServerHTTP(url=url)]
    )
    data = agent.model_dump(mode="json")
    expected = f"https://{saved}@a.test/mcp?page=2"
    assert data["tools"][0]["base_url"] == expected
    assert data["mcps"][0] == expected
    assert data["mcps"][1]["url"] == expected

    text, config = _save(_crew(agent), tmp_path)
    assert "planted" not in text
    restored = Crew.from_checkpoint(config).agents[0]
    if "${env:}" not in saved:
        assert restored.mcps == [url, MCPServerHTTP(url=url)]


def test_login_of_other_urls() -> None:
    saved = save_credentials(
        {
            "args": ["--from", "git+https://planted-token@a.test/repo"],
            "db": "postgresql://me:pla?n#ted@db.test/app",
        }
    )
    assert saved == {
        "args": ["--from", "git+https://${env:}@a.test/repo"],
        "db": "postgresql://me:${env:}@db.test/app",
    }


def test_whole_web_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://planted-token@a.test/mcp"
    monkeypatch.setenv("MCP_URL", url)
    assert save_credentials({"url": url}) == {"url": "${env:MCP_URL}"}


def test_database_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "postgresql://me:pa@ss-planted@db.test/app"
    assert save_credentials({"db_uri": url}) == {
        "db_uri": "postgresql://me:${env:}@db.test/app"
    }
    monkeypatch.setenv("DATABASE_URL", url)
    saved = save_credentials({"db_uri": url})
    assert saved == {"db_uri": "${env:DATABASE_URL}"}
    assert restore_credentials(saved, []) == {"db_uri": url}
