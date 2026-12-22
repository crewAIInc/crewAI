"""Plan tool that lets an agent keep a checklist for multi-step work."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from crewai.tools.base_tool import BaseTool
from crewai.utilities.i18n import I18N_DEFAULT


_MARKS = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}


class PlanStepItem(BaseModel):
    """One step of the plan."""

    step: str = Field(..., description="What this step does, in a few words.")
    status: Literal["pending", "in_progress", "completed"] = Field(
        default="pending", description="pending, in_progress or completed."
    )


class UpdatePlanSchema(BaseModel):
    """Schema for the update plan tool."""

    steps: list[PlanStepItem] = Field(
        ..., description="The whole plan, in order. Replaces the previous one."
    )


class UpdatePlanTool(BaseTool):
    """Tool that records the agent's plan as a checklist in the conversation.

    The plan lives in the tool result, so it needs no state of its own and
    stays visible to the model for the rest of the run.
    """

    name: str = "Update plan"
    description: str = ""
    args_schema: type[BaseModel] = UpdatePlanSchema

    def _run(self, steps: list[PlanStepItem | dict[str, Any]], **kwargs: Any) -> str:
        """Render the plan as a checklist.

        Args:
            steps: The whole plan, in order.

        Returns:
            The checklist, with a reminder of what to do next.
        """
        items = [PlanStepItem.model_validate(step) for step in steps]
        if not items:
            return "Plan cleared."
        lines = [f"{_MARKS[item.status]} {item.step}" for item in items]
        remaining = sum(item.status != "completed" for item in items)
        tail = (
            "All steps are completed. Check the result, then give your final answer."
            if not remaining
            else f"{remaining} step(s) left. Work on the next one and update the plan as you go."
        )
        return "Plan:\n" + "\n".join(lines) + "\n\n" + tail


def create_plan_tool() -> BaseTool:
    """Create an UpdatePlanTool with its localized description."""
    return UpdatePlanTool(description=I18N_DEFAULT.tools("update_plan"))
