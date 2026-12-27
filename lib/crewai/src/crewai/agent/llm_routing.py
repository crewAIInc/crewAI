"""Pick the model for one run when an agent's ``llm`` names several.

``llm`` takes a list of models, lightest first, each a name, an LLM or its settings
with an optional note on when to use it under ``when``; or a dictionary of model to
that note, or to its settings with the note under ``when``. The choice is
made once, before a kickoff, a crew task or a chat turn starts, and the run happens on
a copy of the agent that has only that model, so runs sharing an agent never change
each other's model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextlib import AbstractContextManager, nullcontext
from contextvars import copy_context
from copy import copy
import logging
from types import MethodType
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
from crewai.llms.base_llm import (
    BaseLLM,
    call_stream_override,
    count_run_usage,
    llm_call_context,
)
from crewai.types.usage_metrics import UsageMetrics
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
# What is known about each OpenAI model so far.
_served_by_decisions: dict[str, bool] = {"gpt-6-luna": True}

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
            # One model; a note on when to use it has nothing to choose between.
            return as_choices([llm]) if "when" in llm else None
        for key, note in llm.items():
            if not _names_a_model(key):
                raise ValueError(
                    f"llm: {key!r} is not a model name crewAI knows. Name each model "
                    "as its key, for example 'gpt-6-luna' or 'provider/model'; one "
                    "model with its settings needs a 'model' key"
                )
            when = note.get("when", "") if isinstance(note, dict) else note
            if not isinstance(when, str):
                raise ValueError(
                    f"llm: the note on when to use {key!r} must be text, or an object "
                    "with the note under 'when' next to the model's settings"
                )
            if isinstance(note, dict) and (named := _SETTINGS_KEYS & note.keys()):
                raise ValueError(
                    f"llm: {key!r} already names the model, so its settings can't have "
                    f"{sorted(named)[0]!r}"
                )
        return [
            LLMChoice(
                llm={
                    "model": key,
                    **{name: value for name, value in note.items() if name != "when"},
                },
                use_when=note.get("when", ""),
            )
            if isinstance(note, dict)
            else LLMChoice(llm=key, use_when=note)
            for key, note in llm.items()
        ]
    if not isinstance(llm, (list, tuple)):
        return None
    if not llm:
        raise ValueError("llm is an empty list; name at least one model")
    return [_list_choice(item) for item in llm]


def _list_choice(item: Any) -> LLMChoice:
    if isinstance(item, LLMChoice):
        return LLMChoice(llm=copy(item.llm), use_when=item.use_when)
    if isinstance(item, BaseModel) and not isinstance(item, BaseLLM):
        item = item.model_dump(exclude_none=True)
    if not isinstance(item, dict) or "when" not in item:
        return LLMChoice(llm=item)
    when = item["when"]
    if not isinstance(when, str):
        raise ValueError(
            f"llm: the note on when to use {item.get('model')!r} must be text"
        )
    return LLMChoice(
        llm={name: value for name, value in item.items() if name != "when"},
        use_when=when,
    )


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


def _labels(choices: list[LLMChoice]) -> list[str]:
    """What each model is called when picking; a repeated name gets its place."""
    names = [cast(BaseLLM, choice.llm).model for choice in choices]
    # A numbered label must not take another model's literal name, even
    # when that model comes later in the list.
    reserved = set(names)
    labels: list[str] = []
    for position, name in enumerate(names, start=1):
        if name not in labels:
            labels.append(name)
            continue
        suffix = position
        while (label := f"{name} ({suffix})") in reserved:
            suffix += 1
        reserved.add(label)
        labels.append(label)
    return labels


def has_choice(agent: Any) -> bool:
    choices = getattr(agent, "llm_choices", None)
    # Another ``llm`` set on the agent since is the caller's choice for every run.
    return choices is not None and agent.llm is choices[0].llm


def copy_for_run(agent: AgentT, **update: Any) -> AgentT:
    """A copy of ``agent`` whose run leaves nothing on the original."""
    # It has its own record of the last tool used, over the same cache.
    handler = agent.tools_handler and agent.tools_handler.model_copy()
    run = agent.model_copy(
        update={
            "agent_executor": None,
            "tools_handler": handler,
            "tools_results": [],
            **update,
        }
    )
    for name, method in list(vars(run).items()):
        # A2A wraps methods on the instance; the copy's still run the original agent.
        if isinstance(method, MethodType):
            run.__dict__[name] = MethodType(method.__func__, run)
    return run


def routed(
    agent: AgentT, request: str | Sequence[LLMMessage], keep: str | None = None
) -> AgentT:
    """A copy of ``agent`` for one run, on the model picked for ``request``.

    ``keep`` is the label of the model an earlier part of the same run was given, which
    is then used again. An agent with one model is returned as it is.
    """
    if not has_choice(agent):
        return agent
    source = cast("Agent", agent)
    choices = cast("list[LLMChoice]", source.llm_choices)
    labels = _labels(choices)
    usage: UsageMetrics | None = None
    if keep is None:
        decider = source.router_llm or source.llm
        for llm in llms_of(source):
            # Raises for a missing key now, not on the first run that gets this model.
            getattr(llm, "_get_sync_client", lambda: None)()
        jev = _jev_client() if isinstance(decider, str) else None
        with (
            count_run_usage(decider) if isinstance(decider, BaseLLM) else nullcontext()
        ) as usage:
            label = _pick(source, choices, decider, jev, request)
    elif keep in labels:
        label = keep
    else:
        label = labels[0]
        _logger.warning(
            "Agent %r no longer lists %s, which this run started on, so it continues "
            "on %s",
            agent.role,
            keep,
            label,
        )
    chosen = cast(BaseLLM, choices[labels.index(label)].llm)
    run = copy_for_run(source, llm=chosen, llm_choices=None, router_llm=None)
    run._routed_to = label
    run._routing_usage = usage
    return cast(AgentT, run)


def streaming_like(agent: Any, run: Any) -> AbstractContextManager[None]:
    """Streams ``run`` when ``agent`` streams: a crew sets that on ``agent.llm`` only.

    For this run alone, since other agents may use the same LLM.
    """
    return call_stream_override(run.llm, bool(run.llm.stream or agent.llm.stream))


def _pick(
    agent: Agent,
    choices: list[LLMChoice],
    decider: Any,
    jev: TypeSafeClient | None,
    request: str | Sequence[LLMMessage],
) -> str:
    options = {
        label: choice.use_when or (_HEAVIER if n else _LIGHTEST)
        for n, (label, choice) in enumerate(zip(_labels(choices), choices, strict=True))
    }

    def ask() -> str:
        listed = "\n".join(f"- {name}: {note}" for name, note in options.items())
        messages: list[LLMMessage] = [
            {"role": "system", "content": f"{_QUESTION}\n\nModels:\n{listed}"},
            {"role": "user", "content": _view(agent, request)},
        ]
        if jev is None and not _uses_decisions_api(decider):
            return _ask_llm(decider, messages, list(options), agent)
        # These two don't go through ``LLM.call``, which is where hooks can change or
        # refuse what is sent. Jev is not an LLM, so hooks see the agent's own there.
        hooked = cast(BaseLLM, agent.llm if jev is not None else decider)
        hooked._invoke_before_llm_call_hooks(messages, agent)
        text = "\n\n".join(
            message_content_text(m) for m in messages if m.get("role") != "system"
        )
        if jev is not None:
            return _ask_jev(jev, decider, text, options)
        return _ask_openai_decisions(decider, text, options, agent)

    try:
        picked = _within_time_limit(ask)
        if picked not in options:
            raise ValueError(f"{picked!r} is not one of the agent's models")
        return picked
    except HookAborted:
        raise
    except Exception as e:
        _logger.warning(
            "Could not choose a model for agent %r, so this run uses %s: %s",
            agent.role,
            next(iter(options)),
            e,
        )
        return next(iter(options))


def _within_time_limit(ask: Callable[[], str]) -> str:
    """``ask()``, given up on after a while: most LLMs have no time limit of their own."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(copy_context().run, ask).result(timeout=_TIMEOUT_SECONDS)
    except FutureTimeoutError as e:
        raise TimeoutError(f"no answer within {_TIMEOUT_SECONDS:g} seconds") from e
    finally:
        # Waiting here would wait for the request that was given up on.
        pool.shutdown(wait=False, cancel_futures=True)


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


def _ask_llm(
    llm: BaseLLM, messages: list[LLMMessage], labels: list[str], agent: Agent
) -> str:
    answer = create_model("ModelForThisRun", model=(Literal[tuple(labels)], ...))
    # An agent that streams must not stream this to its reader.
    with call_stream_override(llm, False):
        response = llm.call(messages, response_model=answer, from_agent=agent)
    if isinstance(response, str):
        response = answer.model_validate_json(response)
    return cast(str, cast(Any, response).model)


def _uses_decisions_api(llm: Any) -> bool:
    """Whether OpenAI's Decisions API serves this model.

    OpenAI doesn't list which models it serves, so a model is asked one fixed question
    the first time it is seen.
    """
    from crewai.llms.providers.openai.completion import OpenAICompletion

    if type(llm) is not OpenAICompletion or llm._on_compatible_server():
        return False
    if llm.model not in _served_by_decisions:
        try:
            _post_decision(llm, "Hello", "Is this a greeting?", {"yes": "", "no": ""})
            _served_by_decisions[llm.model] = True
        except Exception as e:
            # Anything else, such as a busy server, says nothing about the model.
            if getattr(e, "status_code", None) not in (403, 404):
                return False
            _served_by_decisions[llm.model] = False
    return _served_by_decisions[llm.model]


def _post_decision(llm: Any, text: str, question: str, options: dict[str, str]) -> Any:
    return llm._get_sync_client().post(
        "/decisions",
        cast_to=object,
        body={
            "model": llm.model,
            "input": text,
            "questions": [
                {
                    "type": "choice",
                    "name": "model",
                    "instructions": question,
                    "choices": [
                        {"value": name, "description": note}
                        for name, note in options.items()
                    ],
                }
            ],
        },
        options={"timeout": _TIMEOUT_SECONDS, "max_retries": 0},
    )


def _ask_openai_decisions(
    llm: Any, text: str, options: dict[str, str], agent: Agent
) -> str:
    from crewai.events.types.llm_events import LLMCallType

    with llm_call_context():
        llm._emit_call_started_event(messages=text, from_agent=agent)
        try:
            data = _post_decision(llm, text, _QUESTION, options)
            usage = data.get("usage") or {}
            llm._track_token_usage_internal(usage)
            answer = data["answers"][0]
            if answer.get("type") == "refusal":
                raise ValueError(f"{llm.model} declined to answer")
            picked = answer["choice"]
        except Exception as e:
            llm._emit_call_failed_event(error=str(e), from_agent=agent)
            raise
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
    from typesafe_sdk import Choice, RetryPolicy

    question = Choice(instructions=_QUESTION, criteria=options)
    version = model.removeprefix(JEV_PREFIX)
    with client:
        response = client.system_one(
            text,
            {"model": question},
            # "typesafe-ai/jev" is the SDK's default version.
            model=None if version == "jev" else version,
            timeout=_TIMEOUT_SECONDS,
            retry=RetryPolicy(max_retries=0),
        )
    return response.choices["model"].choice
