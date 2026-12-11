"""Memory reset utilities for CrewAI crews and flows."""

from enum import Enum
from pathlib import Path
import subprocess
from typing import Any

import click
from crewai_core.project import configured_project_definition, read_toml

from crewai.flow import Flow
from crewai.memory.unified_memory import Memory
from crewai.project.crew_loader import load_crew
from crewai.utilities.project_utils import get_crews, get_flows


class _ResetStatus(Enum):
    SUCCESS = "success"
    SKIPPED = "skipped"
    FAILED = "failed"


def _reset_flow_memory(flow: Flow[Any]) -> _ResetStatus:
    """Reset memory for a single flow instance and report its status.

    Handles Memory, MemoryScope, and MemorySlice.
    Missing storage is treated as a harmless skip.
    """
    mem = flow.memory
    if mem is None:
        return _ResetStatus.SKIPPED

    try:
        if isinstance(mem, Memory):
            mem.reset_all()
        elif hasattr(mem, "reset"):
            mem.reset()
        elif hasattr(mem, "_memory") and mem._memory is not None:
            mem._memory.reset()
        else:
            return _ResetStatus.SKIPPED
    except FileNotFoundError:
        return _ResetStatus.SKIPPED
    except OSError as exc:
        click.echo(f"Memory reset failed: storage I/O error ({exc}).", err=True)
        return _ResetStatus.FAILED
    except RuntimeError as exc:
        click.echo(f"Memory reset failed: {exc}", err=True)
        return _ResetStatus.FAILED

    return _ResetStatus.SUCCESS


def _configured_json_crew_path() -> Path | None:
    if not Path("pyproject.toml").is_file():
        return None
    pyproject_data = read_toml()
    return configured_project_definition("crew", pyproject_data=pyproject_data)


def _get_json_crew() -> Any | None:
    """Load a JSON-first crew from the current project, if present."""
    crew_path = _configured_json_crew_path()
    if crew_path is None:
        return None

    crew, _ = load_crew(crew_path)
    return crew


def reset_memories_command(
    memory: bool,
    knowledge: bool,
    agent_knowledge: bool,
    kickoff_outputs: bool,
    all: bool,
) -> None:
    """Reset the crew and flow memories.

    Args:
        memory: Whether to reset the unified memory.
        knowledge: Whether to reset the knowledge.
        agent_knowledge: Whether to reset the agents knowledge.
        kickoff_outputs: Whether to reset the latest kickoff task outputs.
        all: Whether to reset all memories.
    """
    try:
        if not any([memory, kickoff_outputs, knowledge, agent_knowledge, all]):
            click.echo(
                "No memory type specified. Please specify at least one type to reset."
            )
            return

        crews = get_crews()
        if json_crew := _get_json_crew():
            crews.append(json_crew)
        flows = get_flows()

        if not crews and not flows:
            raise ValueError("No crew or flow found.")

        for crew in crews:
            if all:
                crew.reset_memories(command_type="all")
                click.echo(
                    f"[Crew ({crew.name if crew.name else crew.id})] Reset memories command has been completed."
                )
                continue
            if memory:
                crew.reset_memories(command_type="memory")
                click.echo(
                    f"[Crew ({crew.name if crew.name else crew.id})] Memory has been reset."
                )
            if kickoff_outputs:
                crew.reset_memories(command_type="kickoff_outputs")
                click.echo(
                    f"[Crew ({crew.name if crew.name else crew.id})] Latest Kickoff outputs stored has been reset."
                )
            if knowledge:
                crew.reset_memories(command_type="knowledge")
                click.echo(
                    f"[Crew ({crew.name if crew.name else crew.id})] Knowledge has been reset."
                )
            if agent_knowledge:
                crew.reset_memories(command_type="agent_knowledge")
                click.echo(
                    f"[Crew ({crew.name if crew.name else crew.id})] Agents knowledge has been reset."
                )

        reset_failed = False

        if all or memory:
            for flow in flows:
                flow_name = flow.name or flow.__class__.__name__
                status = _reset_flow_memory(flow)

                if status is _ResetStatus.FAILED:
                    reset_failed = True
                    continue

                if all:
                    click.echo(
                        f"[Flow ({flow_name})] Reset memories command has been completed."
                    )
                else:
                    click.echo(f"[Flow ({flow_name})] Memory has been reset.")

        if reset_failed:
            raise SystemExit(1)

    except subprocess.CalledProcessError as e:
        click.echo(f"An error occurred while resetting the memories: {e}", err=True)
        click.echo(e.output, err=True)

    except Exception as e:
        click.echo(f"An unexpected error occurred: {e}", err=True)
        raise SystemExit(1) from e
