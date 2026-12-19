"""Handles planning/reasoning for agents before task execution."""

from __future__ import annotations

from collections.abc import Sequence
import json
import logging
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from pydantic import BaseModel, Field

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.reasoning_events import (
    AgentReasoningCompletedEvent,
    AgentReasoningFailedEvent,
    AgentReasoningStartedEvent,
)
from crewai.llm import LLM
from crewai.utilities.i18n import I18N_DEFAULT
from crewai.utilities.llm_utils import create_llm
from crewai.utilities.planning_types import PlanStep
from crewai.utilities.string_utils import sanitize_tool_name


if TYPE_CHECKING:
    from crewai.agent import Agent
    from crewai.agent.planning_config import PlanningConfig
    from crewai.task import Task
    from crewai.tools.base_tool import BaseTool
    from crewai.tools.structured_tool import CrewStructuredTool


class ReasoningPlan(BaseModel):
    """Model representing a reasoning plan for a task."""

    plan: str = Field(description="The detailed reasoning plan for the task.")
    steps: list[PlanStep] = Field(
        default_factory=list, description="Structured steps to execute"
    )
    ready: bool = Field(description="Whether the agent is ready to execute the task.")


class AgentReasoningOutput(BaseModel):
    """Model representing the output of the agent reasoning process."""

    plan: ReasoningPlan = Field(description="The reasoning plan for the task.")


PlanningPlan = ReasoningPlan
AgentPlanningOutput = AgentReasoningOutput


FUNCTION_SCHEMA: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "create_reasoning_plan",
        "description": "Create or refine a reasoning plan for a task with structured steps",
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {
                    "type": "string",
                    "description": "A brief summary of the overall plan.",
                },
                "steps": {
                    "type": "array",
                    "description": "List of discrete steps to execute the plan",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step_number": {
                                "type": "integer",
                                "description": "Step number (1-based)",
                            },
                            "description": {
                                "type": "string",
                                "description": "What to do in this step",
                            },
                            "tool_to_use": {
                                "type": ["string", "null"],
                                "description": "Tool to use for this step, or null if no tool needed",
                            },
                            "depends_on": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "Step numbers this step depends on (empty array if none)",
                            },
                        },
                        "required": [
                            "step_number",
                            "description",
                            "tool_to_use",
                            "depends_on",
                        ],
                        "additionalProperties": False,
                    },
                },
                "ready": {
                    "type": "boolean",
                    "description": "Whether the agent is ready to execute the task.",
                },
            },
            "required": ["plan", "steps", "ready"],
            "additionalProperties": False,
        },
    },
}


class AgentReasoning:
    """
    Handles the agent planning/reasoning process, enabling an agent to reflect
    and create a plan before executing a task.

    Attributes:
        task: The task for which the agent is planning (optional).
        agent: The agent performing the planning.
        config: The planning configuration.
        llm: The language model used for planning.
        logger: Logger for logging events and errors.
        description: Task description or input text for planning.
        expected_output: Expected output description.
    """

    def __init__(
        self,
        agent: Agent,
        task: Task | None = None,
        *,
        description: str | None = None,
        expected_output: str | None = None,
        tools: Sequence[BaseTool | CrewStructuredTool] | None = None,
    ) -> None:
        """Initialize the AgentReasoning with an agent and optional task.

        Args:
            agent: The agent performing the planning.
            task: The task for which the agent is planning (optional).
            description: Task description or input text (used if task is None).
            expected_output: Expected output (used if task is None).
            tools: The tools the run will actually offer the model. The
                executor passes its own list, which holds the tools added at
                kickoff (memory, MCP, skills, files) that ``agent.tools`` and
                ``task.tools`` lack; without it the plan is built around the
                wrong tool list.
        """
        self.agent = agent
        self.task = task
        self._tools = list(tools) if tools is not None else None
        self._description = description or (
            task.description if task else "Complete the requested task"
        )
        self._expected_output = expected_output or (
            task.expected_output if task else "Complete the task successfully"
        )
        self.config = self._get_planning_config()
        self.llm = self._resolve_llm()
        self.logger = logging.getLogger(__name__)

    @property
    def description(self) -> str:
        """Get the task/input description."""
        return self._description

    @property
    def expected_output(self) -> str:
        """Get the expected output."""
        return self._expected_output

    def _get_planning_config(self) -> PlanningConfig:
        """Get the planning configuration from the agent.

        Returns:
            The planning configuration, using defaults if not set.
        """
        from crewai.agent.planning_config import PlanningConfig

        if self.agent.planning_config is not None:
            return self.agent.planning_config
        max_attempts = getattr(self.agent, "max_reasoning_attempts", None)
        if max_attempts is not None:
            return PlanningConfig(max_attempts=max_attempts)
        return PlanningConfig()

    def _resolve_llm(self) -> LLM:
        """Resolve which LLM to use for planning.

        Returns:
            The LLM to use - either from config or the agent's LLM.
        """
        if self.config.llm is not None:
            if isinstance(self.config.llm, LLM):
                return self.config.llm
            return cast(LLM, create_llm(self.config.llm))
        return cast(LLM, self.agent.llm)

    def handle_agent_reasoning(self) -> AgentReasoningOutput:
        """Public method for the planning process that creates and refines a plan
        for the task until the agent is ready to execute it.

        Returns:
            AgentReasoningOutput: The output of the agent planning process.
        """
        task_id = str(self.task.id) if self.task else "kickoff"

        try:
            crewai_event_bus.emit(
                self.agent,
                AgentReasoningStartedEvent(
                    agent_role=self.agent.role,
                    task_id=task_id,
                    attempt=1,
                    from_task=self.task,
                ),
            )
        except Exception:  # noqa: S110
            pass

        try:
            output = self._execute_planning()

            crewai_event_bus.emit(
                self.agent,
                AgentReasoningCompletedEvent(
                    agent_role=self.agent.role,
                    task_id=task_id,
                    plan=output.plan.plan,
                    ready=output.plan.ready,
                    attempt=1,
                    from_task=self.task,
                    from_agent=self.agent,
                ),
            )

            return output
        except Exception as e:
            try:
                crewai_event_bus.emit(
                    self.agent,
                    AgentReasoningFailedEvent(
                        agent_role=self.agent.role,
                        task_id=task_id,
                        error=str(e),
                        attempt=1,
                        from_task=self.task,
                        from_agent=self.agent,
                    ),
                )
            except Exception as event_error:
                logging.error(f"Error emitting planning failed event: {event_error}")

            raise

    def _execute_planning(self) -> AgentReasoningOutput:
        """Execute the planning process.

        Returns:
            The output of the agent planning process.
        """
        plan, steps, ready = self._create_initial_plan()
        plan, steps, ready = self._refine_plan_if_needed(plan, steps, ready)

        reasoning_plan = ReasoningPlan(plan=plan, steps=steps, ready=ready)
        return AgentReasoningOutput(plan=reasoning_plan)

    def _create_initial_plan(self) -> tuple[str, list[PlanStep], bool]:
        """Creates the initial plan for the task.

        Returns:
            A tuple of the plan summary, list of steps, and whether the agent is ready.
        """
        planning_prompt = self._create_planning_prompt()

        if self.llm.supports_function_calling():
            plan, steps, ready = self._call_with_function(
                planning_prompt, "create_plan"
            )
            return plan, steps, ready

        response = self._call_llm_with_prompt(
            prompt=planning_prompt,
            plan_type="create_plan",
        )

        plan, ready = self._parse_planning_response(str(response))
        return plan, [], ready  # No structured steps from text parsing

    def _refine_plan_if_needed(
        self, plan: str, steps: list[PlanStep], ready: bool
    ) -> tuple[str, list[PlanStep], bool]:
        """Refines the plan if the agent is not ready to execute the task.

        Args:
            plan: The current plan.
            steps: The current list of steps.
            ready: Whether the agent is ready to execute the task.

        Returns:
            The refined plan, steps, and whether the agent is ready to execute.
        """

        attempt = 1
        max_attempts = self.config.max_attempts
        task_id = str(self.task.id) if self.task else "kickoff"

        while not ready and (max_attempts is None or attempt < max_attempts):
            attempt += 1

            try:
                crewai_event_bus.emit(
                    self.agent,
                    AgentReasoningStartedEvent(
                        agent_role=self.agent.role,
                        task_id=task_id,
                        attempt=attempt,
                        from_task=self.task,
                    ),
                )
            except Exception:  # noqa: S110
                pass

            # Each refinement attempt opens its own event scope above, so a
            # failed attempt must emit its own terminal event before
            # re-raising: the outer handler in handle_agent_reasoning emits
            # exactly one failed event for attempt 1's scope, and without
            # this one that scope would leak and the next ending event in
            # this context would pop it instead of its own opener.
            try:
                refine_prompt = self._create_refine_prompt(plan)

                if self.llm.supports_function_calling():
                    plan, steps, ready = self._call_with_function(
                        refine_prompt, "refine_plan"
                    )
                else:
                    response = self._call_llm_with_prompt(
                        prompt=refine_prompt,
                        plan_type="refine_plan",
                    )
                    plan, ready = self._parse_planning_response(str(response))
                    steps = []

                try:
                    crewai_event_bus.emit(
                        self.agent,
                        AgentReasoningCompletedEvent(
                            agent_role=self.agent.role,
                            task_id=task_id,
                            plan=plan,
                            ready=ready,
                            attempt=attempt,
                            from_task=self.task,
                            from_agent=self.agent,
                        ),
                    )
                except Exception:  # noqa: S110
                    pass
            except Exception as e:
                try:
                    crewai_event_bus.emit(
                        self.agent,
                        AgentReasoningFailedEvent(
                            agent_role=self.agent.role,
                            task_id=task_id,
                            error=str(e),
                            attempt=attempt,
                            from_task=self.task,
                            from_agent=self.agent,
                        ),
                    )
                except Exception:  # noqa: S110
                    pass
                raise

            if max_attempts is not None and attempt >= max_attempts:
                self.logger.warning(
                    f"Agent planning reached maximum attempts ({max_attempts}) "
                    "without being ready. Proceeding with current plan."
                )
                break

        return plan, steps, ready

    def _call_with_function(
        self, prompt: str, plan_type: Literal["create_plan", "refine_plan"]
    ) -> tuple[str, list[PlanStep], bool]:
        """Calls the LLM with function calling to get a plan.

        Args:
            prompt: The prompt to send to the LLM.
            plan_type: The type of plan being created.

        Returns:
            A tuple containing the plan summary, list of steps, and whether the agent is ready.
        """
        self.logger.debug(f"Using function calling for {plan_type} planning")

        from crewai.hooks.dispatch import HookAborted

        try:
            system_prompt = self._get_system_prompt()

            def _create_reasoning_plan(
                plan: str,
                steps: list[dict[str, Any]] | None = None,
                ready: bool = True,
            ) -> str:
                """Return the planning result in JSON string form."""
                return json.dumps({"plan": plan, "steps": steps or [], "ready": ready})

            response = self.llm.call(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                tools=[FUNCTION_SCHEMA],
                available_functions={"create_reasoning_plan": _create_reasoning_plan},
                from_task=self.task,
                from_agent=self.agent,
            )
            try:
                result = json.loads(response)
                if "plan" in result and "ready" in result:
                    steps: list[PlanStep] = []
                    raw_steps = result.get("steps", [])
                    try:
                        for step_data in raw_steps:
                            step = PlanStep(
                                step_number=step_data.get("step_number", 0),
                                description=step_data.get("description", ""),
                                tool_to_use=step_data.get("tool_to_use"),
                                depends_on=step_data.get("depends_on", []),
                            )
                            steps.append(step)
                    except Exception as step_error:
                        self.logger.warning(
                            f"Failed to parse step: {step_data}, error: {step_error}"
                        )
                    return result["plan"], steps, result["ready"]
            except (json.JSONDecodeError, KeyError):
                pass

            response_str = str(response)
            return (
                response_str,
                [],
                "READY: I am ready to execute the task." in response_str,
            )

        except HookAborted:
            raise
        except Exception as e:
            self.logger.warning(
                f"Error during function calling: {e!s}. Falling back to text parsing."
            )

            try:
                system_prompt = self._get_system_prompt()

                fallback_response = self.llm.call(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    from_task=self.task,
                    from_agent=self.agent,
                )

                fallback_str = str(fallback_response)
                return (
                    fallback_str,
                    [],
                    "READY: I am ready to execute the task." in fallback_str,
                )
            except HookAborted:
                raise
            except Exception as inner_e:
                self.logger.error(f"Error during fallback text parsing: {inner_e!s}")
                return (
                    "Failed to generate a plan due to an error.",
                    [],
                    True,
                )  # Default to ready to avoid getting stuck

    def _call_llm_with_prompt(
        self,
        prompt: str,
        plan_type: Literal["create_plan", "refine_plan"],
    ) -> str:
        """Calls the LLM with the planning prompt.

        Args:
            prompt: The prompt to send to the LLM.
            plan_type: The type of plan being created.

        Returns:
            The LLM response.
        """
        system_prompt = self._get_system_prompt()

        response = self.llm.call(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            from_task=self.task,
            from_agent=self.agent,
        )
        return str(response)

    def _get_system_prompt(self) -> str:
        """Get the system prompt for planning.

        Returns:
            The system prompt, either custom or from I18N_DEFAULT.
        """
        if self.config.system_prompt is not None:
            return self.config.system_prompt

        try:
            return I18N_DEFAULT.retrieve("planning", "system_prompt")
        except (KeyError, AttributeError):
            return I18N_DEFAULT.retrieve("reasoning", "initial_plan").format(
                role=self.agent.role,
                goal=self.agent.goal,
                backstory=self._get_agent_backstory(),
            )

    def _get_agent_backstory(self) -> str:
        """Safely gets the agent's backstory, providing a default if not available.

        Returns:
            The agent's backstory or a default value.
        """
        return getattr(self.agent, "backstory", "No backstory provided")

    def _create_planning_prompt(self) -> str:
        """Creates a prompt for the agent to plan the task.

        Returns:
            The planning prompt.
        """
        available_tools = self._format_available_tools()

        if self.config.plan_prompt is not None:
            return self.config.plan_prompt.format(
                role=self.agent.role,
                goal=self.agent.goal,
                backstory=self._get_agent_backstory(),
                description=self.description,
                expected_output=self.expected_output,
                tools=available_tools,
                max_steps=self.config.max_steps,
            )

        try:
            return I18N_DEFAULT.retrieve("planning", "create_plan_prompt").format(
                description=self.description,
                expected_output=self.expected_output,
                tools=available_tools,
                max_steps=self.config.max_steps,
            )
        except (KeyError, AttributeError):
            return I18N_DEFAULT.retrieve("reasoning", "create_plan_prompt").format(
                role=self.agent.role,
                goal=self.agent.goal,
                backstory=self._get_agent_backstory(),
                description=self.description,
                expected_output=self.expected_output,
                tools=available_tools,
            )

    def _format_available_tools(self) -> str:
        """Formats the available tools for inclusion in the prompt.

        Returns:
            Comma-separated list of tool names.
        """
        try:
            tools: Sequence[Any] = []
            if self._tools is not None:
                tools = self._tools
            else:
                if self.task:
                    tools = self.task.tools or []
                if not tools:
                    tools = getattr(self.agent, "tools", []) or []
            if not tools:
                return "No tools available"
            return ", ".join(sanitize_tool_name(tool.name) for tool in tools)
        except (AttributeError, TypeError):
            return "No tools available"

    def _create_refine_prompt(self, current_plan: str) -> str:
        """Creates a prompt for the agent to refine its plan.

        Args:
            current_plan: The current plan.

        Returns:
            The refine prompt.
        """
        if self.config.refine_prompt is not None:
            return self.config.refine_prompt.format(
                role=self.agent.role,
                goal=self.agent.goal,
                backstory=self._get_agent_backstory(),
                current_plan=current_plan,
                max_steps=self.config.max_steps,
            )

        try:
            return I18N_DEFAULT.retrieve("planning", "refine_plan_prompt").format(
                current_plan=current_plan,
            )
        except (KeyError, AttributeError):
            return I18N_DEFAULT.retrieve("reasoning", "refine_plan_prompt").format(
                role=self.agent.role,
                goal=self.agent.goal,
                backstory=self._get_agent_backstory(),
                current_plan=current_plan,
            )

    @staticmethod
    def _parse_planning_response(response: str) -> tuple[str, bool]:
        """Parses the planning response to extract the plan and readiness.

        Args:
            response: The LLM response.

        Returns:
            The plan and whether the agent is ready to execute the task.
        """
        if not response:
            return "No plan was generated.", False

        plan = response
        ready = "READY: I am ready to execute the task." in response

        return plan, ready


AgentPlanning = AgentReasoning


def _call_llm_with_reasoning_prompt(
    llm: LLM,
    prompt: str,
    task: Task,
    reasoning_agent: Agent,
    backstory: str,
    plan_type: Literal["initial_plan", "refine_plan"],
) -> str:
    """Deprecated: Calls the LLM with the reasoning prompt.

    This function is kept for backward compatibility.

    Args:
        llm: The language model to use.
        prompt: The prompt to send to the LLM.
        task: The task for which the agent is reasoning.
        reasoning_agent: The agent performing the reasoning.
        backstory: The agent's backstory.
        plan_type: The type of plan being created.

    Returns:
        The LLM response.
    """
    system_prompt = I18N_DEFAULT.retrieve("reasoning", plan_type).format(
        role=reasoning_agent.role,
        goal=reasoning_agent.goal,
        backstory=backstory,
    )

    response = llm.call(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        from_task=task,
        from_agent=reasoning_agent,
    )
    return str(response)
