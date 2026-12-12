from crewai.tasks.task_output import TaskOutput


def test_explicit_summary_is_preserved() -> None:
    output = TaskOutput(
        description="Write a very long report about quarterly revenue trends",
        summary="Q3 revenue summary",
        agent="analyst",
        raw="...",
    )

    assert output.summary == "Q3 revenue summary"


def test_summary_survives_model_round_trip() -> None:
    output = TaskOutput(
        description="Write a very long report about quarterly revenue trends",
        summary="Q3 revenue summary",
        agent="analyst",
        raw="...",
    )

    restored = TaskOutput.model_validate(output.model_dump())

    assert restored.summary == "Q3 revenue summary"


def test_summary_defaults_to_description_excerpt() -> None:
    output = TaskOutput(
        description="one two three four five six seven eight nine ten eleven",
        agent="analyst",
        raw="...",
    )

    assert output.summary == "one two three four five six seven eight nine ten..."
