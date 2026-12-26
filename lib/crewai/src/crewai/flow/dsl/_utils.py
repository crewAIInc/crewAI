from __future__ import annotations

import json
import logging
import sys
from typing import Any, ParamSpec, TypeVar

from pydantic import BaseModel, ValidationError
from typing_extensions import TypeIs

from crewai.flow.flow_definition import (
    FlowActionDefinition,
    FlowCodeActionDefinition,
    FlowConfigDefinition,
    FlowConversationalDefinition,
    FlowConversationalRouterDefinition,
    FlowDefinition,
    FlowDictStateDefinition,
    FlowHumanFeedbackDefinition,
    FlowMethodDefinition,
    FlowPersistenceDefinition,
    FlowPydanticStateDefinition,
    FlowStateDefinition,
    FlowUnknownStateDefinition,
    _object_ref,
    log_flow_definition_issues,
)
from crewai.flow.flow_wrappers import (
    FlowMethod,
)


P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)

_FLOW_METHOD_DEFINITION_ATTR = "__flow_method_definition__"
_FLOW_METHOD_METADATA_ATTRS = [
    "__conversational_only__",
    "__flow_method_definition__",
    "__flow_persistence_config__",
    "__human_feedback_config__",
]


def is_flow_method(obj: Any) -> TypeIs[FlowMethod[Any, Any]]:
    """Check if the object carries Flow method wrapper metadata."""
    return hasattr(obj, _FLOW_METHOD_DEFINITION_ATTR)


def _should_include_flow_method(flow_class: type, method: Any) -> bool:
    if getattr(method, "__conversational_only__", False):
        return bool(getattr(flow_class, "conversational", False))
    return True


def _is_conversational_flow(flow_class: type) -> bool:
    return bool(getattr(flow_class, "conversational", False))


def _get_inherited_conversational_method(
    flow_class: type,
    attr_name: str,
) -> Any | None:
    if not _is_conversational_flow(flow_class):
        return None

    for base in flow_class.__mro__[1:]:
        inherited = base.__dict__.get(attr_name)
        if inherited is None:
            continue
        if getattr(inherited, "__conversational_only__", False) and is_flow_method(
            inherited
        ):
            return inherited
    return None


def _stamp_inherited_conversational_metadata(
    method: Any,
    inherited: Any,
) -> Any:
    for attr in _FLOW_METHOD_METADATA_ATTRS:
        if hasattr(inherited, attr):
            setattr(method, attr, getattr(inherited, attr))
    return method


def _method_action(method: Any) -> FlowActionDefinition:
    return FlowCodeActionDefinition(ref=f"{method.__module__}:{method.__qualname__}")


def _set_flow_method_definition(
    wrapper: FlowMethod[P, R],
    definition: FlowMethodDefinition,
) -> None:
    setattr(wrapper, _FLOW_METHOD_DEFINITION_ATTR, definition)


def _get_flow_method_definition(method: Any) -> FlowMethodDefinition | None:
    definition = getattr(method, _FLOW_METHOD_DEFINITION_ATTR, None)
    if isinstance(definition, FlowMethodDefinition):
        return definition
    if definition is not None:
        return FlowMethodDefinition.model_validate(definition)
    return None


def _merge_flow_method_definition(
    wrapper: FlowMethod[P, R],
    definition: FlowMethodDefinition,
) -> None:
    existing = _get_flow_method_definition(wrapper)
    if existing is None:
        _set_flow_method_definition(wrapper, definition)
        return

    updates = {
        field_name: getattr(definition, field_name)
        for field_name in definition.model_fields_set
    }
    _set_flow_method_definition(
        wrapper,
        existing.model_copy(deep=True, update=updates),
    )


def _is_json_serializable(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _serialize_static_value(
    value: Any,
    path: str,
) -> Any:
    if value is None or _is_json_serializable(value):
        return value

    to_config = getattr(value, "to_config_dict", None)
    if callable(to_config):
        try:
            config = to_config()
            if _is_json_serializable(config):
                return config
        except Exception:
            logger.debug(
                "Failed to serialize %s via to_config_dict().",
                path,
                exc_info=True,
            )

    if isinstance(value, BaseModel):
        try:
            data = value.model_dump(mode="json")
            if _is_json_serializable(data):
                return data
        except Exception:
            logger.debug(
                "Failed to serialize %s via Pydantic model_dump().",
                path,
                exc_info=True,
            )

    ref = _object_ref(value)
    logger.warning(
        "Flow definition value at %s is not fully serializable; "
        "preserved import reference %s.",
        path,
        ref,
    )
    return {"ref": ref}


def _state_ref(value: Any) -> str | None:
    if value is None:
        return None
    target = value if isinstance(value, type) else type(value)
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", None)
    if module and qualname:
        return f"{module}:{qualname}"
    return None


def _build_state_definition(flow_class: type) -> FlowStateDefinition | None:
    from pydantic import BaseModel as PydanticBaseModel

    state_value = getattr(flow_class, "_initial_state_t", None)
    if isinstance(state_value, TypeVar):
        state_value = None
    initial_state = getattr(flow_class, "initial_state", None)
    if initial_state is not None:
        state_value = initial_state

    if state_value is None:
        return None
    if state_value is dict or isinstance(state_value, dict):
        default = None
        if isinstance(state_value, dict):
            default = _serialize_static_value(state_value, "state.default")
        return FlowDictStateDefinition(default=default)
    if isinstance(state_value, type) and issubclass(state_value, PydanticBaseModel):
        return FlowPydanticStateDefinition(ref=_state_ref(state_value))
    if isinstance(state_value, PydanticBaseModel):
        return FlowPydanticStateDefinition(
            ref=_state_ref(state_value),
            default=_serialize_static_value(state_value, "state.default"),
        )
    logger.warning(
        "Flow definition state could not serialize state type %s.",
        _object_ref(state_value),
    )
    return FlowUnknownStateDefinition(ref=_state_ref(state_value))


def _build_config_definition(flow_class: type) -> FlowConfigDefinition:
    config_field_names = set(FlowConfigDefinition.model_fields)
    field_defaults = {
        name: field.get_default(call_default_factory=True)
        for name, field in getattr(flow_class, "model_fields", {}).items()
        if name in config_field_names
    }
    values: dict[str, Any] = {}
    for field_name, default in field_defaults.items():
        value = getattr(flow_class, field_name, default)
        if field_name == "input_provider":
            # A string value is already a ref; only live objects degrade.
            values[field_name] = (
                value if value is None or isinstance(value, str) else _object_ref(value)
            )
        else:
            values[field_name] = _serialize_static_value(value, f"config.{field_name}")
    return FlowConfigDefinition(**values)


def _build_human_feedback_definition(
    method: Any,
    path: str,
) -> FlowHumanFeedbackDefinition | None:
    config = getattr(method, "__human_feedback_config__", None)
    if config is None:
        return None
    emit = getattr(config, "emit", None)
    return FlowHumanFeedbackDefinition(
        message=str(config.message),
        emit=[str(value) for value in emit] if emit is not None else None,
        # llm and provider stay live: the engine consumes them in-process and
        # the contract degrades them to serializable forms at JSON dump time.
        llm=getattr(config, "llm", None),
        default_outcome=getattr(config, "default_outcome", None),
        metadata=_serialize_static_value(
            getattr(config, "metadata", None), f"{path}.metadata"
        ),
        provider=getattr(config, "provider", None),
        learn=bool(getattr(config, "learn", False)),
        learn_source=str(getattr(config, "learn_source", "hitl")),
        learn_strict=bool(getattr(config, "learn_strict", False)),
        answer_in_chat=bool(getattr(config, "answer_in_chat", False)),
    )


def _build_persistence_definition(value: Any) -> FlowPersistenceDefinition | None:
    config = getattr(value, "__flow_persistence_config__", None)
    if config is None:
        return None
    return FlowPersistenceDefinition(
        enabled=True,
        verbose=bool(getattr(config, "verbose", False)),
        # The backend stays live: the engine persists through the exact
        # instance the user configured; the contract degrades it to a
        # serialized config at JSON dump time.
        persistence=getattr(config, "persistence", None),
    )


def _resolves_to_itself(cls: type[BaseModel]) -> bool:
    """Whether ``module.qualname`` would actually import ``cls`` back.

    The loader splits a ref on its last dot, so a nested class projects
    ``module.Outer.Route`` and ``module.Outer`` is then looked up as a module
    that does not exist. A ``create_model()`` class held only in a local or a
    dict is not reachable under its qualname either. Checked against the
    already-imported module so projecting never triggers an import.
    """
    module = sys.modules.get(cls.__module__)
    return module is not None and getattr(module, cls.__qualname__, None) is cls


def _python_reference(value: Any) -> dict[str, str] | None:
    """Project a class as the dotted ``{"python": ...}`` ref the contract uses.

    The same shape a crew agent's ``response_format`` is declared with, so a
    projected definition reloads into a live class instead of an opaque ref.
    """
    if value is None:
        return None

    reason: str | None = None
    if not isinstance(value, type) or not issubclass(value, BaseModel):
        reason = "is not a Pydantic model class"
    elif "<locals>" in value.__qualname__:
        # A dotted path through ``<locals>`` cannot be imported back, so the
        # ref would only fail when something tried to reload it.
        reason = "is defined inside a function and cannot be imported by path"
    elif not _resolves_to_itself(value):
        reason = "cannot be imported by its module path"

    if reason is not None:
        logger.warning(
            "Conversational router response_format %r %s; dropping it from the "
            "definition. The router will use its synthesized response format.",
            value,
            reason,
        )
        return None

    return {"python": f"{value.__module__}.{value.__qualname__}"}


def _build_conversational_router_definition(
    router_config: Any,
    path: str,
) -> FlowConversationalRouterDefinition | None:
    if router_config is None:
        return None

    routes = getattr(router_config, "routes", None)
    return FlowConversationalRouterDefinition(
        prompt=getattr(router_config, "prompt", None),
        response_format=_python_reference(
            getattr(router_config, "response_format", None)
        ),
        llm=_serialize_static_value(getattr(router_config, "llm", None), f"{path}.llm"),
        routes=[str(route) for route in routes] if routes is not None else None,
        route_descriptions=getattr(router_config, "route_descriptions", None),
        default_intent=getattr(router_config, "default_intent", "converse"),
        fallback_intent=getattr(router_config, "fallback_intent", "converse"),
        intent_field=str(getattr(router_config, "intent_field", "intent")),
    )


def _build_conversational_definition(
    flow_class: type,
) -> FlowConversationalDefinition | None:
    if not _is_conversational_flow(flow_class):
        return None

    config = getattr(flow_class, "conversational_config", None)
    builtin_routes = getattr(flow_class, "builtin_routes", ("converse", "end"))
    internal_routes = getattr(
        flow_class,
        "internal_routes",
        ("answer_from_history",),
    )
    if config is None:
        return FlowConversationalDefinition(
            enabled=True,
            builtin_routes=[str(route) for route in builtin_routes],
            internal_routes=[str(route) for route in internal_routes],
        )

    default_intents = getattr(config, "default_intents", None)
    visible_agent_outputs = getattr(config, "visible_agent_outputs", None)
    return FlowConversationalDefinition(
        enabled=True,
        system_prompt=getattr(config, "system_prompt", None),
        respect_context_window=getattr(config, "respect_context_window", True),
        llm=_serialize_static_value(getattr(config, "llm", None), "conversational.llm"),
        router=_build_conversational_router_definition(
            getattr(config, "router", None),
            "conversational.router",
        ),
        answer_from_history_prompt=getattr(config, "answer_from_history_prompt", None),
        default_intents=(
            [str(intent) for intent in default_intents]
            if default_intents is not None
            else None
        ),
        intent_llm=_serialize_static_value(
            getattr(config, "intent_llm", None),
            "conversational.intent_llm",
        ),
        answer_from_history_llm=_serialize_static_value(
            getattr(config, "answer_from_history_llm", None),
            "conversational.answer_from_history_llm",
        ),
        visible_agent_outputs=(
            "all"
            if visible_agent_outputs == "all"
            else [str(output) for output in visible_agent_outputs]
            if visible_agent_outputs is not None
            else None
        ),
        defer_trace_finalization=bool(
            getattr(config, "defer_trace_finalization", True)
        ),
        trace_scope=getattr(config, "trace_scope", None),
        external_editable_state=list(getattr(config, "external_editable_state", ())),
        builtin_routes=[str(route) for route in builtin_routes],
        internal_routes=[str(route) for route in internal_routes],
    )


def _build_method_definition(
    method: Any,
    path: str,
) -> FlowMethodDefinition:
    fragment = _get_flow_method_definition(method)
    if fragment is None:
        method_definition = FlowMethodDefinition(do=_method_action(method))
    else:
        method_definition = fragment.model_copy(
            deep=True, update={"do": _method_action(method)}
        )

    if method_definition.description is None:
        # The router catalog describes a route from its handler's docstring.
        # Projecting it makes that description survive serialization, so a
        # declaration can carry one too.
        docstring = getattr(method, "__doc__", None)
        if docstring and docstring.strip():
            method_definition.description = docstring.strip().split("\n", 1)[0].strip()

    human_feedback = _build_human_feedback_definition(method, f"{path}.human_feedback")
    if human_feedback is not None:
        method_definition.human_feedback = human_feedback
        if human_feedback.emit:
            method_definition.router = True
            method_definition.emit = None

    method_definition.persist = _build_persistence_definition(method)

    return method_definition


def _iter_flow_methods(flow_class: type) -> dict[str, Any]:
    methods: dict[str, Any] = {}
    # Underscore names are not skipped: an explicitly decorated method
    # registers whatever its name, and undecorated private helpers carry
    # no flow metadata for is_flow_method() to match.
    for attr_name in flow_class.__dict__:
        try:
            attr_value = getattr(flow_class, attr_name)
        except AttributeError:
            continue
        if is_flow_method(attr_value) and _should_include_flow_method(
            flow_class, attr_value
        ):
            methods[attr_name] = attr_value
            continue

        inherited = _get_inherited_conversational_method(flow_class, attr_name)
        if inherited is not None and callable(attr_value):
            methods[attr_name] = _stamp_inherited_conversational_metadata(
                attr_value, inherited
            )

    # Inherited flow methods belong to the subclass's definition too, so they
    # run and pick up class-level config such as ``@persist``. ``getattr``
    # resolves the most-derived override; an undecorated override opts out.
    for base in reversed(flow_class.__mro__[1:]):
        for attr_name, raw_value in base.__dict__.items():
            if attr_name in methods:
                continue
            if not is_flow_method(raw_value):
                continue
            try:
                attr_value = getattr(flow_class, attr_name)
            except AttributeError:
                continue
            if is_flow_method(attr_value) and _should_include_flow_method(
                flow_class, attr_value
            ):
                methods[attr_name] = attr_value

    # A wrapped method whose name collides with a base Flow model field
    # (e.g. ``checkpoint``) is absorbed by Pydantic as a field; the underlying
    # function is preserved as the field default. Recover those so the
    # definition still reflects every method once the class is built.
    for field_name, field in getattr(flow_class, "model_fields", {}).items():
        if field_name in methods:
            continue
        default = getattr(field, "default", None)
        if is_flow_method(default) and _should_include_flow_method(flow_class, default):
            methods[field_name] = default
    return methods


def _flow_definition_validation_error(
    flow_class: type, exc: ValidationError
) -> ValueError:
    errors = exc.errors()
    if errors:
        detail = errors[0].get("msg", str(exc))
        if isinstance(detail, str) and detail.startswith("Value error, "):
            detail = detail.removeprefix("Value error, ")
    else:
        detail = str(exc)
    class_name = getattr(flow_class, "__name__", "Flow")
    return ValueError(f"Invalid flow definition for {class_name}: {detail}")


def _build_flow_definition_from_class(
    flow_class: type,
    namespace: dict[str, Any] | None = None,
) -> FlowDefinition:
    methods: dict[str, FlowMethodDefinition] = {}
    flow_methods = _iter_flow_methods(flow_class)
    if namespace is not None:
        for attr_name, attr_value in namespace.items():
            if is_flow_method(attr_value) and _should_include_flow_method(
                flow_class, attr_value
            ):
                flow_methods[attr_name] = attr_value

    for method_name, method in flow_methods.items():
        methods[method_name] = _build_method_definition(
            method, f"methods.{method_name}"
        )

    description = None
    docstring = flow_class.__doc__
    if docstring:
        description = docstring.strip()

    try:
        definition = FlowDefinition(
            name=getattr(flow_class, "__name__", "Flow"),
            description=description,
            state=_build_state_definition(flow_class),
            config=_build_config_definition(flow_class),
            persist=_build_persistence_definition(flow_class),
            conversational=_build_conversational_definition(flow_class),
            methods=methods,
        )
    except ValidationError as exc:
        raise _flow_definition_validation_error(flow_class, exc) from exc
    log_flow_definition_issues(definition)
    return definition


def build_flow_definition(
    flow_class: type,
    namespace: dict[str, Any] | None = None,
) -> FlowDefinition:
    """Build a FlowDefinition from a Python Flow class."""
    return _build_flow_definition_from_class(flow_class, namespace)
