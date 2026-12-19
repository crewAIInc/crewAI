from crewai.events.depends import Depends
from crewai.events.handler_graph import build_execution_plan


def test_duplicate_dependencies_produce_valid_execution_plan() -> None:
    def prerequisite(source, event):
        pass

    def dependent(source, event):
        pass

    plan = build_execution_plan(
        [prerequisite, dependent],
        {dependent: [Depends(prerequisite), Depends(prerequisite)]},
    )

    assert plan == [{prerequisite}, {dependent}]
