"""TaskOutput summary preservation."""

from crewai.tasks.task_output import TaskOutput


def test_provided_summary_is_kept() -> None:
    output = TaskOutput(
        description="one two three",
        agent="agent",
        summary="my own summary",
        raw="result",
    )
    assert output.summary == "my own summary"


def test_summary_defaults_to_description_excerpt() -> None:
    output = TaskOutput(description="one two three", agent="agent", raw="result")
    assert output.summary == "one two three..."
