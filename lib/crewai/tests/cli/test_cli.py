"""Tests for CLI commands that require crewai core (reset-memories).

Non-core CLI tests (train, test, version, deploy, login, flow_add_crew)
have moved to lib/cli/tests/test_cli.py.
"""

from contextlib import ExitStack
from unittest import mock

from click.testing import CliRunner
from crewai.crew import Crew
from crewai.flow import Flow
from crewai.memory.memory_scope import MemoryScope
from crewai.memory.types import MemoryRecord
from crewai.memory.unified_memory import Memory
from crewai_cli.cli import reset_memories
import pytest


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def mock_crew():
    _mock = mock.Mock(spec=Crew, name="test_crew")
    _mock.name = "test_crew"
    return _mock


@pytest.fixture
def mock_get_crews(mock_crew):
    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[mock_crew]
    ) as mock_get_crew, mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories._get_json_crew", return_value=None
    ):
        yield mock_get_crew


def test_reset_all_memories(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-a"])

    call_count = 0
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="all")
        assert (
            f"[Crew ({crew.name})] Reset memories command has been completed."
            in result.output
        )
        call_count += 1

    assert call_count == 1, "reset_memories should have been called once"


def test_reset_memory(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-m"])
    call_count = 0
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="memory")
        assert (
            f"[Crew ({crew.name})] Memory has been reset." in result.output
        )
        call_count += 1

    assert call_count == 1, "reset_memories should have been called once"


def test_reset_short_flag_deprecated_maps_to_memory(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-s"])
    assert "deprecated" in result.output.lower()
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="memory")
        assert f"[Crew ({crew.name})] Memory has been reset." in result.output


def test_reset_entity_flag_deprecated_maps_to_memory(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-e"])
    assert "deprecated" in result.output.lower()
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="memory")
        assert f"[Crew ({crew.name})] Memory has been reset." in result.output


def test_reset_long_flag_deprecated_maps_to_memory(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-l"])
    assert "deprecated" in result.output.lower()
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="memory")
        assert f"[Crew ({crew.name})] Memory has been reset." in result.output


def test_reset_kickoff_outputs(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-k"])
    call_count = 0
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="kickoff_outputs")
        assert (
            f"[Crew ({crew.name})] Latest Kickoff outputs stored has been reset."
            in result.output
        )
        call_count += 1

    assert call_count == 1, "reset_memories should have been called once"


def test_reset_multiple_legacy_flags_collapsed_to_single_memory_reset(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["-s", "-l"])
    assert "deprecated" in result.output.lower()
    call_count = 0
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="memory")
        assert f"[Crew ({crew.name})] Memory has been reset." in result.output
        call_count += 1

    assert call_count == 1, "reset_memories should have been called once"


def test_reset_knowledge(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["--knowledge"])
    call_count = 0
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="knowledge")
        assert f"[Crew ({crew.name})] Knowledge has been reset." in result.output
        call_count += 1

    assert call_count == 1, "reset_memories should have been called once"


def test_reset_agent_knowledge(mock_get_crews, runner):
    result = runner.invoke(reset_memories, ["--agent-knowledge"])
    call_count = 0
    for crew in mock_get_crews.return_value:
        crew.reset_memories.assert_called_once_with(command_type="agent_knowledge")
        assert f"[Crew ({crew.name})] Agents knowledge has been reset." in result.output
        call_count += 1

    assert call_count == 1, "reset_memories should have been called once"


def test_reset_memory_from_many_crews(mock_get_crews, runner):
    crews = []
    for crew_id in ["id-1234", "id-5678"]:
        mock_crew = mock.Mock(spec=Crew)
        mock_crew.name = None
        mock_crew.id = crew_id
        crews.append(mock_crew)

    mock_get_crews.return_value = crews

    result = runner.invoke(reset_memories, ["--knowledge"])

    call_count = 0
    for crew in crews:
        call_count += 1
        crew.reset_memories.assert_called_once_with(command_type="knowledge")
        assert f"[Crew ({crew.id})] Knowledge has been reset." in result.output

    assert call_count == 2, "reset_memories should have been called twice"


@pytest.fixture
def mock_flow():
    _mock = mock.Mock()
    _mock.name = "TestFlow"
    _mock.memory = mock.Mock()
    _mock.memory.reset = mock.Mock()
    return _mock


@pytest.fixture
def mock_get_flows(mock_flow):
    with mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[mock_flow]
    ) as mock_get_flow, mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories._get_json_crew", return_value=None
    ):
        yield mock_get_flow


def test_reset_flow_memory(mock_get_flows, mock_flow, runner):
    result = runner.invoke(reset_memories, ["-m"])
    mock_flow.memory.reset.assert_called_once()
    assert "[Flow (TestFlow)] Memory has been reset." in result.output


def test_reset_flow_unified_memory_uses_full_reset(runner, tmp_path):
    flow = mock.Mock()
    flow.name = "TestFlow"
    flow.memory = Memory(
        storage=str(tmp_path / "db"),
        llm=mock.Mock(),
        embedder=lambda texts: [[0.1] * 4 for _ in texts],
    )

    with mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[flow]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories._get_json_crew", return_value=None
    ), mock.patch.object(
        Memory, "reset_all"
    ) as reset_all, mock.patch.object(
        Memory, "reset"
    ) as reset:
        result = runner.invoke(reset_memories, ["-m"])

    reset_all.assert_called_once_with()
    reset.assert_not_called()
    assert "[Flow (TestFlow)] Memory has been reset." in result.output


def test_reset_flow_all_memories(mock_get_flows, mock_flow, runner):
    result = runner.invoke(reset_memories, ["-a"])
    mock_flow.memory.reset.assert_called_once()
    assert "[Flow (TestFlow)] Reset memories command has been completed." in result.output


def test_reset_flow_knowledge_no_effect(mock_get_flows, mock_flow, runner):
    result = runner.invoke(reset_memories, ["--knowledge"])
    mock_flow.memory.reset.assert_not_called()
    assert "[Flow (TestFlow)]" not in result.output


def test_reset_no_crew_or_flow_found(runner):
    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories._get_json_crew", return_value=None
    ):
        result = runner.invoke(reset_memories, ["-m"])
        assert "No crew or flow found." in result.output


def test_reset_json_crew_memory(mock_crew, runner, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "crew.jsonc").write_text("{}")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.crewai]\ntype = "crew"\ndefinition = "crew.jsonc"\n'
    )

    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.load_crew",
        return_value=(mock_crew, {}),
    ) as mock_load_crew:
        result = runner.invoke(reset_memories, ["-m"])

    mock_load_crew.assert_called_once_with((tmp_path / "crew.jsonc").resolve())
    mock_crew.reset_memories.assert_called_once_with(command_type="memory")
    assert f"[Crew ({mock_crew.name})] Memory has been reset." in result.output


def test_reset_invalid_json_crew_blocks_reset(
    mock_crew, runner, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "crew.jsonc").write_text("{invalid")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.crewai]\ntype = "crew"\ndefinition = "crew.jsonc"\n'
    )

    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[mock_crew]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.load_crew",
        side_effect=ValueError("invalid JSON"),
    ) as mock_load_crew:
        result = runner.invoke(reset_memories, ["-m"])

    mock_load_crew.assert_called_once_with((tmp_path / "crew.jsonc").resolve())
    mock_crew.reset_memories.assert_not_called()
    assert result.exit_code != 0
    assert "An unexpected error occurred: invalid JSON" in result.output


def test_reset_json_crew_skipped_for_declared_flow_project(
    mock_crew, runner, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "crew.jsonc").write_text("{}")
    (tmp_path / "pyproject.toml").write_text('[tool.crewai]\ntype = "flow"\n')

    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.load_crew",
        return_value=(mock_crew, {}),
    ) as mock_load_crew:
        result = runner.invoke(reset_memories, ["-m"])

    mock_load_crew.assert_not_called()
    mock_crew.reset_memories.assert_not_called()
    assert "No crew or flow found." in result.output


def test_reset_crew_and_flow_memory(mock_crew, mock_flow, runner):
    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[mock_crew]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[mock_flow]
    ), mock.patch(
        "crewai.utilities.reset_memories._get_json_crew", return_value=None
    ):
        result = runner.invoke(reset_memories, ["-m"])
        mock_crew.reset_memories.assert_called_once_with(command_type="memory")
        mock_flow.memory.reset.assert_called_once()
        assert f"[Crew ({mock_crew.name})] Memory has been reset." in result.output
        assert "[Flow (TestFlow)] Memory has been reset." in result.output


def test_reset_flow_memory_none(runner):
    mock_flow = mock.Mock()
    mock_flow.name = "NoMemFlow"
    mock_flow.memory = None
    with mock.patch(
        "crewai.utilities.reset_memories.get_crews", return_value=[]
    ), mock.patch(
        "crewai.utilities.reset_memories.get_flows", return_value=[mock_flow]
    ), mock.patch(
        "crewai.utilities.reset_memories._get_json_crew", return_value=None
    ):
        result = runner.invoke(reset_memories, ["-m"])
        assert "[Flow (NoMemFlow)] Memory has been reset." in result.output


def test_reset_no_memory_flags(runner):
    result = runner.invoke(
        reset_memories,
    )
    assert (
        result.output
        == "Please specify at least one memory type to reset using the appropriate flags.\n"
    )


@pytest.fixture(params=["memory", "scope", "slice"])
def resettable_flow(request, tmp_path, monkeypatch):
    memory = Memory(storage=str(tmp_path / "db"))
    view = memory
    if request.param == "scope":
        view = memory.scope("/project")
    elif request.param == "slice":
        view = memory.slice(["/project"])
    flow = Flow(name="TestFlow", memory=view, tracing=False)
    monkeypatch.setattr("crewai.utilities.reset_memories.get_crews", list)
    monkeypatch.setattr("crewai.utilities.reset_memories.get_flows", lambda: [flow])
    monkeypatch.setattr("crewai.utilities.reset_memories._get_json_crew", lambda: None)
    return memory


@pytest.mark.parametrize("flag", ["--memory", "--all"])
@pytest.mark.parametrize(
    "error", [OSError("storage unavailable"), RuntimeError("reset failed")]
)
def test_reset_flow_memory_failure(resettable_flow, flag, error, runner):
    with mock.patch.object(resettable_flow._storage, "reset", side_effect=error):
        result = runner.invoke(reset_memories, [flag])

    assert result.exit_code == 1
    assert str(error) in result.stderr
    assert "Memory has been reset." not in result.stdout
    assert "Reset memories command has been completed." not in result.stdout


@pytest.mark.parametrize("flag", ["--memory", "--all"])
def test_reset_flow_memory_missing_storage(resettable_flow, flag, runner):
    with mock.patch.object(
        resettable_flow._storage, "reset", side_effect=FileNotFoundError("missing store")
    ):
        result = runner.invoke(reset_memories, [flag])

    assert result.exit_code == 0
    assert result.stderr == ""
    assert "[Flow (TestFlow)]" in result.stdout


@pytest.mark.parametrize("flag", ["--memory", "--all"])
def test_reset_flow_unbound_memory_scope(flag, runner, monkeypatch):
    flow = Flow(
        name="RestoredFlow", memory=MemoryScope(root_path="/project"), tracing=False
    )
    monkeypatch.setattr("crewai.utilities.reset_memories.get_crews", list)
    monkeypatch.setattr("crewai.utilities.reset_memories.get_flows", lambda: [flow])
    monkeypatch.setattr("crewai.utilities.reset_memories._get_json_crew", lambda: None)

    result = runner.invoke(reset_memories, [flag])

    assert result.exit_code == 1
    assert "MemoryScope is not bound to a Memory" in result.stderr
    assert "[Flow (RestoredFlow)]" not in result.stdout


@pytest.mark.parametrize("flag", ["--memory", "--all"])
def test_reset_multiple_flows_stops_at_first_error(flag, runner, tmp_path, monkeypatch):
    """Earlier resets persist, and flows after a failure are not attempted."""
    with ExitStack() as stack:
        flows = []
        memories = []
        for name in ("FirstFlow", "FailingFlow", "LastFlow"):
            memory = Memory(storage=str(tmp_path / name))
            stack.callback(memory.close)
            # Seed the real store without an embedding or model provider.
            memory._storage.save([MemoryRecord(content=name, embedding=[1.0, 0.0])])
            assert memory._storage.count() == 1
            memories.append(memory)
            flows.append(Flow(name=name, memory=memory, tracing=False))
        monkeypatch.setattr("crewai.utilities.reset_memories.get_crews", list)
        monkeypatch.setattr("crewai.utilities.reset_memories.get_flows", lambda: flows)
        monkeypatch.setattr(
            "crewai.utilities.reset_memories._get_json_crew", lambda: None
        )

        def fail_second_reset(**_kwargs):
            assert memories[0]._storage.count() == 0
            raise OSError("second store unavailable")

        with (
            mock.patch.object(
                memories[1]._storage,
                "reset",
                side_effect=fail_second_reset,
            ) as failed_reset,
            mock.patch.object(
                memories[2]._storage, "reset", wraps=memories[2]._storage.reset
            ) as last_reset,
        ):
            result = runner.invoke(reset_memories, [flag])

        assert result.exit_code == 1
        assert "second store unavailable" in result.stderr
        assert "[Flow (FirstFlow)]" in result.stdout
        assert "[Flow (FailingFlow)]" not in result.stdout
        assert "[Flow (LastFlow)]" not in result.stdout
        failed_reset.assert_called_once()
        last_reset.assert_not_called()
        assert [memory._storage.count() for memory in memories] == [0, 1, 1]
