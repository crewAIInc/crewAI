"""Pick the model for one run when an agent's ``llm`` names several.

``llm`` takes a list of models, lightest first, or a dictionary of model to a note
on when to use it. The choice is made once, before a kickoff, a crew task or a chat
turn starts, and the run happens on a copy of the agent that has only that model, so
runs sharing an agent never change each other's model.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
import logging
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, TypeVar, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    PlainSerializer,
    create_model,
)

from crewai.agents.agent_builder.base_agent import (
    _serialize_llm_ref,
    _validate_llm_ref,
)
from crewai.hooks.dispatch import HookAborted
from crewai.llm import LLM
from crewai.llms.base_llm import BaseLLM, call_stream_override, llm_call_context
from crewai.utilities.llm_utils import create_llm
from crewai.utilities.message_utils import message_content_text
from crewai.utilities.types import LLMMessage


if TYPE_CHECKING:
    from typesafe_sdk import TypeSafeClient

    from crewai.agent.core import Agent
    from crewai.agents.agent_builder.base_agent import BaseAgent


_logger = logging.getLogger(__name__)

JEV_PREFIX: Final = "typesafe-ai/"
_SETTINGS_KEYS: Final = {"model", "model_name", "deployment_name", "llm_type"}

_QUESTION: Final = (
    "Which model should handle the last request? Pick the first one, in the order "
    "given, that can do the whole job well."
)
_LIGHTEST: Final = "The lightest and cheapest model. For work it can do well."
_HEAVIER: Final = (
    "A stronger, more expensive model. Only for work the models before it would "
    "likely get wrong."
)
_MAX_MESSAGES: Final = 6
_MAX_CHARS: Final = 4000
_TIMEOUT_SECONDS: Final = 15.0

AgentT = TypeVar("AgentT", bound="BaseAgent")


class LLMChoice(BaseModel):
    """One of the models an agent can run on."""

    llm: Annotated[
        str | BaseLLM | None,
        BeforeValidator(_validate_llm_ref),
        AfterValidator(create_llm),
        PlainSerializer(_serialize_llm_ref, return_type=dict | None, when_used="json"),
    ]
    use_when: str = Field(default="", description="When to pick this model.")


def _names_a_model(key: Any) -> bool:
    return isinstance(key, str) and (
        "/" in key
        or LLM._validate_model_in_constants(key, LLM._infer_provider_from_model(key))
    )


def as_choices(llm: Any) -> list[LLMChoice] | None:
    """The models ``llm`` names, or None when it is one model or its settings."""
    if isinstance(llm, dict):
        if not llm or _SETTINGS_KEYS & llm.keys():
            return None
        for key, note in llm.items():
            if not _names_a_model(key):
                raise ValueError(
                    f"llm: {key!r} is not a model name crewAI knows. Name each model "
                    "as its key, for example 'gpt-6-luna' or 'provider/model'; one "
                    "model with its settings needs a 'model' key"
                )
            if not isinstance(note, str):
                raise ValueError(
                    f"llm: the note on when to use {key!r} must be text. For a model "
                    "with its own settings, pass a list of LLM objects"
                )
        return [LLMChoice(llm=key, use_when=note) for key, note in llm.items()]
    if not isinstance(llm, (list, tuple)):
        return None
    if not llm:
        raise ValueError("llm is an empty list; name at least one model")
    return [
        LLMChoice(llm=copy(item.llm), use_when=item.use_when)
        if isinstance(item, LLMChoice)
        else LLMChoice(llm=item)
        for item in llm
    ]


def llms_of(agent: BaseAgent) -> list[BaseLLM]:
    """Every model that can spend tokens for ``agent``, each once."""
    choices = getattr(agent, "llm_choices", None) or []
    found = [
        agent.llm,
        *(choice.llm for choice in choices),
        getattr(agent, "router_llm", None),
    ]
    return list({id(llm): llm for llm in found if isinstance(llm, BaseLLM)}.values())


def split_choices(values: dict[str, Any]) -> dict[str, Any]:
    """``values`` with several models under ``llm`` moved to ``llm_choices``.

    ``llm`` keeps the first one, so an agent's ``llm`` is always a single model.
    """
    choices = as_choices(values.get("llm"))
    if choices is None:
        return values
    return {
        **values,
        "llm": choices[0].llm,
        "llm_choices": choices if len(choices) > 1 else None,
    }


def resolve_router_llm(value: Any) -> Any:
    """``router_llm`` as an LLM; a Jev model stays a name, since it only decides."""
    if value is None or (isinstance(value, str) and value.startswith(JEV_PREFIX)):
        return value
    return create_llm(value)


def serialize_router_llm(value: Any) -> str | dict[str, Any] | None:
    return value if isinstance(value, str) else _serialize_llm_ref(value)


def has_choice(agent: Any) -> bool:
    choices = getattr(agent, "llm_choices", None)
    # Another ``llm`` set on the agent since is the caller's choice for every run.
    return choices is not None and agent.llm is choices[0].llm


def routed(
    agent: AgentT, request: str | Sequence[LLMMessage], position: int | None = None
) -> AgentT:
    """A copy of ``agent`` for one run, on the model picked for ``request``.

    ``position`` is the model an earlier part of the same run was given, which is then
    kept. An agent with one model is returned as it is.
    """
    if not has_choice(agent):
        return agent
    source = cast("Agent", agent)
    choices = cast("list[LLMChoice]", source.llm_choices)
    usage = None
    if position is None:
        decider = source.router_llm or source.llm
        for llm in llms_of(source):
            # Raises for a missing key now, not on the first run that gets this model.
            getattr(llm, "_get_sync_client", lambda: None)()
        jev = _jev_client() if isinstance(decider, str) else None
        metered = decider if isinstance(decider, BaseLLM) else None
        before = metered.get_token_usage_summary() if metered else None
        position = _pick(source, choices, decider, jev, request)
        if metered and before:
            usage = metered.get_token_usage_summary().delta_since(before)
    elif position >= len(choices):
        # The agent lists fewer models than when the run paused.
        position = 0
    chosen = cast(BaseLLM, choices[position].llm)
    if cast(BaseLLM, source.llm).stream:
        chosen.stream = True
    run = source.model_copy(
        update={
            "llm": chosen,
            "llm_choices": None,
            "router_llm": None,
            "agent_executor": None,
        }
    )
    run._llm_position = position
    run._routing_usage = usage
    return cast(AgentT, run)


def _pick(
    agent: Agent,
    choices: list[LLMChoice],
    decider: Any,
    jev: TypeSafeClient | None,
    request: str | Sequence[LLMMessage],
) -> int:
    options: dict[str, str] = {}
    for n, choice in enumerate(choices):
        name = cast(BaseLLM, choice.llm).model
        label = f"{name} ({n + 1})" if name in options else name
        options[label] = choice.use_when or (_HEAVIER if n else _LIGHTEST)
    try:
        text = _view(agent, request)
        if jev is not None:
            picked = _ask_jev(jev, decider, text, options)
        elif _is_openai_decision_model(decider):
            picked = _ask_openai_decisions(decider, text, options, agent)
        else:
            picked = _ask_llm(decider, text, options, agent)
        return list(options).index(picked)
    except HookAborted:
        raise
    except Exception as e:
        _logger.warning(
            "Could not choose a model for agent %r, so this run uses %s: %s",
            agent.role,
            next(iter(options)),
            e,
        )
        return 0


def _shorten(text: str) -> str:
    if len(text) <= _MAX_CHARS:
        return text
    half = _MAX_CHARS // 2
    return f"{text[:half]}\n[...]\n{text[-half:]}"


def _view(agent: Agent, request: str | Sequence[LLMMessage]) -> str:
    """What the decider reads: who the agent is and the end of the conversation."""
    if isinstance(request, str):
        lines = [f"user: {_shorten(request)}"]
    else:
        spoken = [m for m in request if m.get("role") in ("user", "assistant")]
        lines = [
            f"{m['role']}: {_shorten(message_content_text(m))}"
            for m in spoken[-_MAX_MESSAGES:]
        ]
    return "\n\n".join([f"Agent: {agent.role}. Goal: {_shorten(agent.goal)}", *lines])


def _ask_llm(llm: BaseLLM, text: str, options: dict[str, str], agent: Agent) -> str:
    listed = "\n".join(f"- {name}: {note}" for name, note in options.items())
    answer = create_model("ModelForThisRun", model=(Literal[tuple(options)], ...))
    # An agent that streams must not stream this to its reader.
    with call_stream_override(llm, False):
        response = llm.call(
            [
                {"role": "system", "content": f"{_QUESTION}\n\nModels:\n{listed}"},
                {"role": "user", "content": text},
            ],
            response_model=answer,
            from_agent=agent,
        )
    if isinstance(response, str):
        response = answer.model_validate_json(response)
    return cast(str, cast(Any, response).model)


def _is_openai_decision_model(llm: Any) -> bool:
    """Whether OpenAI's Decisions API serves this model: today, only GPT-6 Luna."""
    from crewai.llms.providers.openai.completion import OpenAICompletion

    return (
        type(llm) is OpenAICompletion
        and llm.model == "gpt-6-luna"
        and not llm._on_compatible_server()
    )


def _ask_openai_decisions(
    llm: Any, text: str, options: dict[str, str], agent: Agent
) -> str:
    from crewai.events.types.llm_events import LLMCallType

    with llm_call_context():
        llm._emit_call_started_event(messages=text, from_agent=agent)
        try:
            data = llm._get_sync_client().post(
                "/decisions",
                cast_to=object,
                body={
                    "model": llm.model,
                    "input": text,
                    "questions": [
                        {
                            "type": "choice",
                            "name": "model",
                            "instructions": _QUESTION,
                            "choices": [
                                {"value": name, "description": note}
                                for name, note in options.items()
                            ],
                        }
                    ],
                },
                options={"timeout": _TIMEOUT_SECONDS},
            )
            picked = data["answers"][0]["choice"]
        except Exception as e:
            llm._emit_call_failed_event(error=str(e), from_agent=agent)
            raise
        usage = data.get("usage") or {}
        llm._track_token_usage_internal(usage)
        llm._emit_call_completed_event(
            response=picked,
            call_type=LLMCallType.LLM_CALL,
            from_agent=agent,
            messages=text,
            usage=usage,
        )
    return cast(str, picked)


def _jev_client() -> TypeSafeClient:
    try:
        from typesafe_sdk import TypeSafeClient
    except ImportError as e:
        raise ImportError(
            "A Jev router_llm needs the 'typesafe-sdk' package: uv add typesafe-sdk"
        ) from e
    return TypeSafeClient()


def _ask_jev(
    client: TypeSafeClient, model: str, text: str, options: dict[str, str]
) -> str:
    from typesafe_sdk import Choice

    question = Choice(instructions=_QUESTION, criteria=options)
    version = model.removeprefix(JEV_PREFIX)
    with client:
        response = client.system_one(
            text,
            {"model": question},
            # "typesafe-ai/jev" is the SDK's default version.
            model=None if version == "jev" else version,
        )
    return response.choices["model"].choice
