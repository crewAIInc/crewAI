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
import json
import logging
import sys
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
# For a chat turn, a second question in the same call (see ``acknowledgement``).
_WAIT_QUESTION: Final = (
    "Will the agent need a while before it can answer the last request: reading several "
    "things, drafting something, or comparing? Then one short line first tells the "
    "person what it's doing."
)
_WAIT_OPTIONS: Final = {
    "yes": "It takes a while: the person should hear what the agent is about to do first.",
    "no": "A quick answer: a greeting or thanks, a yes or no, or one quick lookup.",
}
_MAX_MESSAGES: Final = 6
_MAX_CHARS: Final = 4000
_TIMEOUT_SECONDS: Final = 15.0
# What is known about each OpenAI model so far.
_served_by_decisions: dict[str, bool] = {"gpt-6-luna": True}

AgentT = TypeVar("AgentT", bound="BaseAgent")
# What a decider is asked, by name: the instructions, and each option with its note.
Questions = dict[str, tuple[str, dict[str, str]]]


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
    labels: list[str] = []
    for n, choice in enumerate(choices):
        name = cast(BaseLLM, choice.llm).model
        labels.append(f"{name} ({n + 1})" if name in labels else name)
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
    agent: AgentT,
    request: str | Sequence[LLMMessage],
    keep: str | None = None,
    ask_wait: bool = False,
) -> AgentT:
    """A copy of ``agent`` for one run, on the model picked for ``request``.

    ``keep`` is the label of the model an earlier part of the same run was given, which
    is then used again. An agent with one model is returned as it is. ``ask_wait`` also
    asks whether the request takes a while, kept as the copy's ``_takes_a_while``.
    """
    if not has_choice(agent):
        return agent
    source = cast("Agent", agent)
    choices = cast("list[LLMChoice]", source.llm_choices)
    labels = _labels(choices)
    usage: UsageMetrics | None = None
    waits = False
    if keep is None:
        decider = source.router_llm or source.llm
        for llm in llms_of(source):
            # Raises for a missing key now, not on the first run that gets this model.
            getattr(llm, "_get_sync_client", lambda: None)()
        jev = _jev_client() if isinstance(decider, str) else None
        with (
            count_run_usage(decider) if isinstance(decider, BaseLLM) else nullcontext()
        ) as usage:
            label, waits = _pick(source, choices, decider, jev, request, ask_wait)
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
    run._takes_a_while = waits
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
    ask_wait: bool,
) -> tuple[str, bool]:
    """The model's label and, when asked, whether the request takes a while."""
    options = {
        label: choice.use_when or (_HEAVIER if n else _LIGHTEST)
        for n, (label, choice) in enumerate(zip(_labels(choices), choices, strict=True))
    }

    questions: Questions = {"model": (_QUESTION, options)}
    if ask_wait:
        questions["wait"] = (_WAIT_QUESTION, _WAIT_OPTIONS)

    def ask() -> dict[str, str]:
        messages: list[LLMMessage] = [
            {"role": "system", "content": _instructions(questions)},
            {"role": "user", "content": _view(agent, request)},
        ]
        if jev is None and not _uses_decisions_api(decider):
            return _ask_llm(decider, messages, questions, agent)
        # These two don't go through ``LLM.call``, which is where hooks can change or
        # refuse what is sent. Jev is not an LLM, so hooks see the agent's own there.
        hooked = cast(BaseLLM, agent.llm if jev is not None else decider)
        hooked._invoke_before_llm_call_hooks(messages, agent)
        text = "\n\n".join(
            message_content_text(m) for m in messages if m.get("role") != "system"
        )
        if jev is not None:
            return _ask_jev(jev, decider, text, questions)
        return _ask_openai_decisions(decider, text, questions, agent)

    try:
        answers = _within_time_limit(ask)
        picked = answers["model"]
        if picked not in options:
            raise ValueError(f"{picked!r} is not one of the agent's models")
        return picked, answers.get("wait") == "yes"
    except HookAborted:
        raise
    except Exception as e:
        _logger.warning(
            "Could not choose a model for agent %r, so this run uses %s: %s",
            agent.role,
            next(iter(options)),
            e,
        )
        return next(iter(options)), False


def takes_a_while(
    agent: Agent, llm: BaseLLM, request: str | Sequence[LLMMessage]
) -> bool:
    """Whether ``request`` takes a while, for an agent whose only model is ``llm``.

    Always False when OpenAI's Decisions API doesn't serve the model: any other way of
    asking costs a request of its own.
    """
    if not _uses_decisions_api(llm):
        return False
    messages: list[LLMMessage] = [{"role": "user", "content": _view(agent, request)}]
    llm._invoke_before_llm_call_hooks(messages, agent)
    text = "\n\n".join(message_content_text(m) for m in messages)
    questions: Questions = {"wait": (_WAIT_QUESTION, _WAIT_OPTIONS)}
    return _ask_openai_decisions(llm, text, questions, agent)["wait"] == "yes"


def _instructions(questions: Questions) -> str:
    """The questions as text, for a decider that is asked with a regular request."""
    parts = []
    for name, (instructions, options) in questions.items():
        listed = "\n".join(f"- {option}: {note}" for option, note in options.items())
        heading = "Models" if name == "model" else "Options"
        part = f"{instructions}\n\n{heading}:\n{listed}"
        parts.append(f"{name}: {part}" if len(questions) > 1 else part)
    return "\n\n".join(parts)


def _within_time_limit(ask: Callable[[], dict[str, str]]) -> dict[str, str]:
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
    llm: BaseLLM, messages: list[LLMMessage], questions: Questions, agent: Agent
) -> dict[str, str]:
    fields: dict[str, Any] = {
        name: (Literal[tuple(options)], ...) for name, (_, options) in questions.items()
    }
    answer = create_model("ModelForThisRun", **fields)
    # An agent that streams must not stream this to its reader.
    with call_stream_override(llm, False):
        response = llm.call(messages, response_model=answer, from_agent=agent)
    if isinstance(response, str):
        response = answer.model_validate_json(response)
    return {name: cast(str, getattr(response, name)) for name in questions}


def _uses_decisions_api(llm: Any) -> bool:
    """Whether OpenAI's Decisions API serves this model.

    OpenAI doesn't list which models it serves, so a model is asked one fixed question
    the first time it is seen.
    """
    # Not imported for a model of another provider: it loads the whole OpenAI SDK.
    provider = sys.modules.get("crewai.llms.providers.openai.completion")
    if (
        provider is None
        or type(llm) is not provider.OpenAICompletion
        or llm._on_compatible_server()
    ):
        return False
    if llm.model not in _served_by_decisions:
        try:
            _post_decision(
                llm, "Hello", {"model": ("Is this a greeting?", {"yes": "", "no": ""})}
            )
            _served_by_decisions[llm.model] = True
        except Exception as e:
            # Anything else, such as a busy server, says nothing about the model.
            if getattr(e, "status_code", None) not in (403, 404):
                return False
            _served_by_decisions[llm.model] = False
    return _served_by_decisions[llm.model]


def _post_decision(llm: Any, text: str, questions: Questions) -> Any:
    return llm._get_sync_client().post(
        "/decisions",
        cast_to=object,
        body={
            "model": llm.model,
            "input": text,
            "questions": [
                {
                    "type": "choice",
                    "name": name,
                    "instructions": instructions,
                    "choices": [
                        {"value": option, "description": note}
                        for option, note in options.items()
                    ],
                }
                for name, (instructions, options) in questions.items()
            ],
        },
        options={"timeout": _TIMEOUT_SECONDS, "max_retries": 0},
    )


def _ask_openai_decisions(
    llm: Any, text: str, questions: Questions, agent: Agent
) -> dict[str, str]:
    from crewai.events.types.llm_events import LLMCallType

    with llm_call_context():
        llm._emit_call_started_event(messages=text, from_agent=agent)
        try:
            data = _post_decision(llm, text, questions)
            usage = data.get("usage") or {}
            llm._track_token_usage_internal(usage)
            answers = {answer["name"]: answer for answer in data["answers"]}
            picked = {
                name: answers[name]["choice"]
                for name in questions
                if answers.get(name, {}).get("choice")
            }
            unanswered = ", ".join(name for name in questions if name not in picked)
            if next(iter(questions)) not in picked:
                raise ValueError(f"{llm.model} declined to answer: {unanswered}")
            if unanswered:
                _logger.warning("%s declined to answer: %s", llm.model, unanswered)
        except Exception as e:
            llm._emit_call_failed_event(error=str(e), from_agent=agent)
            raise
        llm._emit_call_completed_event(
            # One answer reads as it always has.
            response=picked["model"]
            if len(picked) == 1 and "model" in picked
            else json.dumps(picked),
            call_type=LLMCallType.LLM_CALL,
            from_agent=agent,
            messages=text,
            usage=usage,
        )
    return picked


def _jev_client() -> TypeSafeClient:
    try:
        from typesafe_sdk import TypeSafeClient
    except ImportError as e:
        raise ImportError(
            "A Jev router_llm needs the 'typesafe-sdk' package: uv add typesafe-sdk"
        ) from e
    return TypeSafeClient()


def _ask_jev(
    client: TypeSafeClient, model: str, text: str, questions: Questions
) -> dict[str, str]:
    from typesafe_sdk import Choice, RetryPolicy

    version = model.removeprefix(JEV_PREFIX)
    with client:
        response = client.system_one(
            text,
            {
                name: Choice(instructions=instructions, criteria=options)
                for name, (instructions, options) in questions.items()
            },
            # "typesafe-ai/jev" is the SDK's default version.
            model=None if version == "jev" else version,
            timeout=_TIMEOUT_SECONDS,
            retry=RetryPolicy(max_retries=0),
        )
    return {
        name: response.choices[name].choice
        for name in questions
        if name in response.choices
    }
