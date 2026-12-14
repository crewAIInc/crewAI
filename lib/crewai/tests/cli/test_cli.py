"""Tests for CLI commands that require crewai core (reset-memories).

Non-core CLI tests (train, test, version, deploy, login, flow_add_crew)
have moved to lib/cli/tests/test_cli.py.
"""

from pathlib import Path
from unittest import mock

from click.testing import CliRunner
from crewai.crew import Crew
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


@pytest.mark.parametrize("flag", ["-m", "-a"])
@pytest.mark.parametrize("error_type", [OSError, RuntimeError])
def test_reset_flow_memory_failure(
    mock_get_flows, mock_flow, runner, flag, error_type
):
    """Unexpected storage errors must produce a non-zero exit code."""
    mock_flow.memory.reset.side_effect = error_type("storage failure")

    result = runner.invoke(reset_memories, [flag])

    mock_flow.memory.reset.assert_called_once()
    assert result.exit_code == 1
    assert "storage failure" in result.output
    assert "[Flow (TestFlow)] Memory has been reset." not in result.output
    assert (
        "[Flow (TestFlow)] Reset memories command has been completed."
        not in result.output
    )


@pytest.mark.parametrize("flag", ["-m", "-a"])
def test_reset_flow_missing_storage(
    mock_get_flows, mock_flow, runner, flag
):
    """Missing storage is harmless and should not fail the command."""
    mock_flow.memory.reset.side_effect = FileNotFoundError(
        "storage does not exist"
    )

    result = runner.invoke(reset_memories, [flag])

    mock_flow.memory.reset.assert_called_once()
    assert result.exit_code == 0


def test_reset_multiple_flows_with_failure(
    mock_get_flows, mock_flow, runner
):
    """A failed flow should not prevent other flows from being reset."""
    mock_flow.memory.reset.side_effect = OSError("storage failure")

    healthy_flow = mock.Mock()
    healthy_flow.name = "HealthyFlow"
    healthy_flow.memory = mock.Mock()

    mock_get_flows.return_value = [mock_flow, healthy_flow]

    result = runner.invoke(reset_memories, ["-m"])

    mock_flow.memory.reset.assert_called_once()
    healthy_flow.memory.reset.assert_called_once()
    assert result.exit_code == 1
    assert "[Flow (TestFlow)] Memory has been reset." not in result.output
    assert "[Flow (HealthyFlow)] Memory has been reset." in result.output
