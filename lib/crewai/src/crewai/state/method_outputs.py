"""Keep flow method output types across a checkpoint restore.

A checkpoint stores method outputs as JSON, so a Pydantic model or dataclass
comes back as a ``dict``. Its type is recorded next to it on write, and on
restore the ``dict`` is validated back into that type if the flow references it:
in any method's return annotation, or as a class its own module defines.
Lists and dicts of models are not recorded and restore as JSON.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from typing import Any, get_args, get_origin

from pydantic import BaseModel, TypeAdapter


logger = logging.getLogger(__name__)

_TYPE_KEYS = {"output": "output_type", "human_feedback": "human_feedback_type"}
# A HumanFeedbackResult keeps the reviewed method output in its own ``output``.
_FEEDBACK_OUTPUT_TYPE_KEYS = {
    "output": "feedback_output_type",
    "human_feedback": "human_feedback_output_type",
}


def _type_path(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _add_allowed_types(annotation: Any, allowed: dict[str, Any]) -> None:
    """Add every class in ``annotation`` to ``allowed``, keyed by type path.

    A generic such as ``Box[Quote]`` is stored whole under ``Box``, so its
    items are rebuilt as ``Quote`` too.
    """
    origin = get_origin(annotation)
    if isinstance(annotation, type):
        allowed[_type_path(annotation)] = annotation
    elif isinstance(origin, type):
        allowed[_type_path(origin)] = annotation
    for arg in get_args(annotation):
        _add_allowed_types(arg, allowed)


def _is_structured(value: Any) -> bool:
    return isinstance(value, BaseModel) or dataclasses.is_dataclass(value)


def _own_module_type(path: str, own_module: str) -> type | None:
    """Return the model or dataclass at ``path`` if ``own_module`` defines it.

    Nothing is imported, and a class the module only imports is refused, so a
    checkpoint cannot pick an unrelated class that does work when it is built.
    """
    module_name, _, qualname = path.partition(":")
    if module_name != own_module:
        return None
    found: Any = sys.modules.get(module_name)
    for part in qualname.split("."):
        found = getattr(found, part, None)
    if not isinstance(found, type) or found.__module__ != own_module:
        return None
    if issubclass(found, BaseModel) or dataclasses.is_dataclass(found):
        return found
    return None


def record_output_types(entry: Any) -> Any:
    """Return a copy of a method output entry with its structured value types.

    Args:
        entry: An entry from ``Flow._method_outputs``.

    Returns:
        The entry with a ``module:qualname`` path for each Pydantic model or
        dataclass value, including the ``output`` of a ``HumanFeedbackResult``.
    """
    from crewai.flow.human_feedback import HumanFeedbackResult

    if not isinstance(entry, dict):
        return entry
    recorded = dict(entry)
    for key, type_key in _TYPE_KEYS.items():
        value = entry.get(key)
        if _is_structured(value):
            recorded[type_key] = _type_path(type(value))
        if isinstance(value, HumanFeedbackResult) and _is_structured(value.output):
            recorded[_FEEDBACK_OUTPUT_TYPE_KEYS[key]] = _type_path(type(value.output))
    return recorded


def rebuild_output_types(
    entry: dict[str, Any], declared: list[Any], *, own_module: str | None = None
) -> dict[str, Any]:
    """Return a copy of a restored entry with its recorded types rebuilt.

    A recorded type is rebuilt if it appears in ``declared``, such as
    ``Quote`` in ``Quote | None`` or ``Box`` in ``Box[Quote]``, or if it is a
    Pydantic model or dataclass defined in ``own_module``. Any other value, or
    one that no longer validates, is kept as its JSON value.

    Args:
        entry: A method output entry read from a checkpoint.
        declared: The types and return annotations allowed for this entry.
        own_module: A module whose own classes are also allowed, such as the
            module that defines the flow.

    Returns:
        The entry without its type paths, with each allowed value rebuilt.
    """
    from crewai.flow.human_feedback import HumanFeedbackResult

    allowed: dict[str, Any] = {}
    for annotation in declared:
        _add_allowed_types(annotation, allowed)

    rebuilt = dict(entry)
    for key, type_key in _TYPE_KEYS.items():
        feedback_output_path = rebuilt.pop(_FEEDBACK_OUTPUT_TYPE_KEYS[key], None)
        if type_key not in rebuilt:
            continue
        path = rebuilt.pop(type_key)
        value = _rebuild(rebuilt[key], path, allowed, own_module)
        if feedback_output_path is not None and isinstance(value, HumanFeedbackResult):
            output = _rebuild(value.output, feedback_output_path, allowed, own_module)
            value = dataclasses.replace(value, output=output)
        rebuilt[key] = value
    return rebuilt


def _rebuild(
    value: Any, path: str, allowed: dict[str, Any], own_module: str | None
) -> Any:
    """Return ``value`` validated into the allowed type at ``path``, or unchanged."""
    cls = allowed.get(path)
    if cls is None and own_module is not None:
        cls = _own_module_type(path, own_module)
    if cls is None:
        logger.warning(
            "Method output type %r is not declared by the flow or defined in its "
            "module; keeping JSON. Name it in a method's return annotation to "
            "restore it.",
            path,
        )
        return value
    try:
        return TypeAdapter(cls).validate_python(value)
    except Exception:
        logger.warning(
            "Could not rebuild method output as %r; keeping JSON.",
            path,
            exc_info=True,
        )
        return value
