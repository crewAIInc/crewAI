"""Record the type of a flow method output so a checkpoint restore can rebuild it.

A checkpoint stores method outputs as JSON, which turns a Pydantic model, a
dataclass or an enum into a plain ``dict`` or value. The class is recorded next
to the output under ``output_type`` and used on restore to rebuild the object.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
import logging
import sys
from typing import Any

from pydantic import BaseModel, TypeAdapter


logger = logging.getLogger(__name__)


# What ``with_output_types`` writes for each kind of method output ('entry' is
# {"method": ..., "output": ...}), and how a restore rebuilds it.
#
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | Output                               | Marker kind     | with_output_types returns                       | Rebuilt on restore with                 |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | str, int, float, bool, None          | -               | the entry as is                                 | not needed                              |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | list / dict of those                 | -               | the entry as is                                 | not needed                              |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | Pydantic BaseModel                   | pydantic        | entry + output_type                             | Cls.model_validate(v)                   |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | dataclass                            | dataclass       | entry + output_type                             | TypeAdapter(Cls).validate_python(v)     |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | Enum                                 | enum            | entry + output_type                             | Cls(v)                                  |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | HumanFeedbackResult as output        | dataclass       | entry + output_type                             | TypeAdapter(HumanFeedbackResult)        |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | entry with a human_feedback key      | - (on that key) | marker only if its output needs one             | HumanFeedbackResult, class is fixed     |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | list[Quote], dict[str, Quote]        | -               | the entry as is                                 | left as list / dict of dicts            |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | tuple, set, datetime, bytes, clients | -               | the entry as is                                 | left as restored                        |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | class defined inside a function      | -               | the entry as is                                 | left as restored                        |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | bare model / dataclass / enum        | as above        | {"method": "", "output": v, "output_type": ...} | as above, restore wraps it the same way |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
# | bare value of any other kind         | -               | the value as is                                 | wrapped as {"method": "", "output": v}  |
# +--------------------------------------+-----------------+-------------------------------------------------+-----------------------------------------+
#
# The marker is a sibling of ``output`` on the entry, never part of the value.
OUTPUT_TYPE_KEY = "output_type"

KIND_PYDANTIC = "pydantic"
KIND_DATACLASS = "dataclass"
KIND_ENUM = "enum"


def describe_output_type(value: Any) -> dict[str, str] | None:
    """Describe the class of ``value`` if JSON would lose it.

    Returns ``{"kind", "ref"}`` for:

    - a Pydantic model  -> ``pydantic``
    - a dataclass (including ``HumanFeedbackResult``)  -> ``dataclass``
    - an ``Enum`` member  -> ``enum``

    Returns ``None`` for everything else: values JSON already round-trips
    (primitives, lists and dicts of them), containers of models, tuples, sets,
    datetimes and other objects, and classes that cannot be found again by
    name, such as ones defined inside a function.
    """
    if isinstance(value, BaseModel):
        kind = KIND_PYDANTIC
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        kind = KIND_DATACLASS
    elif isinstance(value, Enum):
        kind = KIND_ENUM
    else:
        return None

    cls = type(value)
    if "<locals>" in cls.__qualname__:
        return None
    return {"kind": kind, "ref": f"{cls.__module__}:{cls.__qualname__}"}


def as_entry(value: Any) -> dict[str, Any]:
    """Return ``value`` as a ``{"method", "output"}`` entry.

    A bare value, as older checkpoints and hand-built lists hold, becomes the
    output of an unnamed method. This is the one place that decides the shape,
    for both writing a checkpoint and restoring one.
    """
    if isinstance(value, dict) and "method" in value and "output" in value:
        return value
    return {"method": "", "output": value}


def with_output_types(outputs: list[Any]) -> list[Any]:
    """Return copies of method output entries that carry an ``output_type``.

    Per entry:

    - the output needs no marker  -> the entry is kept as is
    - a ``{"method", "output"}`` entry whose output needs one  -> a copy with
      ``output_type`` added next to ``output``
    - a bare value that needs one  -> wrapped as ``{"method": "", "output":
      value, "output_type": ...}``, the shape restore gives bare values
    - the ``human_feedback`` key of an entry is never marked: its class is
      always ``HumanFeedbackResult``, so restore rebuilds it without a marker

    The live entries are left untouched, so the marker only exists in the
    checkpoint.
    """
    described: list[Any] = []
    for raw in outputs:
        entry = as_entry(raw)
        output_type = describe_output_type(entry["output"])
        described.append(
            raw if output_type is None else {**entry, OUTPUT_TYPE_KEY: output_type}
        )
    return described


def _resolve(ref: str) -> Any:
    """Find the class named by ``module:Qualname`` among the loaded modules.

    A checkpoint is data, so it must not decide what gets imported: a module
    that is not already in ``sys.modules`` is not loaded here.
    """
    module_name, _, qualname = ref.partition(":")
    obj: Any = sys.modules.get(module_name)
    for part in qualname.split("."):
        if obj is None:
            break
        obj = getattr(obj, part, None)
    if not isinstance(obj, type):
        raise LookupError(f"{ref} is not loaded")
    return obj


def _rebuild(value: Any, output_type: dict[str, Any]) -> Any:
    cls = _resolve(output_type["ref"])
    kind = output_type["kind"]
    if kind == KIND_PYDANTIC and issubclass(cls, BaseModel):
        return cls.model_validate(value)
    if kind == KIND_DATACLASS and dataclasses.is_dataclass(cls):
        return TypeAdapter(cls).validate_python(value)
    if kind == KIND_ENUM and issubclass(cls, Enum):
        return cls(value)
    raise TypeError(f"{output_type['ref']} is not a {kind}")


def restore_output_entry(raw: Any) -> dict[str, Any]:
    """Rebuild the typed values of one method output as an entry.

    ``raw`` is a ``{"method", "output"}`` entry or a bare value, which
    ``as_entry`` wraps.

    Rebuilds ``output`` from its ``output_type`` marker and ``human_feedback``
    as a ``HumanFeedbackResult``. A value that cannot be rebuilt stays as the
    checkpoint holds it, with a warning. The returned entry has no marker, so
    it looks the same as one from a run that was never checkpointed.
    """
    entry = as_entry(raw)
    restored = {k: v for k, v in entry.items() if k != OUTPUT_TYPE_KEY}

    output_type = entry.get(OUTPUT_TYPE_KEY)
    if output_type is not None:
        try:
            restored["output"] = _rebuild(entry["output"], output_type)
        except Exception as exc:
            logger.warning(
                "Could not restore the output of %r as %s: %s",
                entry.get("method"),
                output_type.get("ref")
                if isinstance(output_type, dict)
                else output_type,
                exc,
            )

    if isinstance(entry.get("human_feedback"), dict):
        from crewai.flow.human_feedback import HumanFeedbackResult

        try:
            restored["human_feedback"] = TypeAdapter(
                HumanFeedbackResult
            ).validate_python(entry["human_feedback"])
        except Exception as exc:
            logger.warning(
                "Could not restore the human feedback of %r: %s",
                entry.get("method"),
                exc,
            )
    return restored
