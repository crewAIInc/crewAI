"""Agent.copy() keeps the platform apps and MCP servers it was configured with."""

from crewai import Agent


def test_copy_keeps_apps_and_mcps() -> None:
    """A copy keeps the apps and MCP references that drive per-run tool loading."""
    agent = Agent(
        role="Researcher",
        goal="Use connected apps",
        backstory="Reads from the team's tools.",
        apps=["gmail", "slack"],
        mcps=["notion"],
    )

    copied = agent.copy()

    assert copied.apps is not None
    assert set(copied.apps) == {"gmail", "slack"}
    assert copied.mcps == ["notion"]
