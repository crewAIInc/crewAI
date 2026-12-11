"""Record the type of a flow method output so a checkpoint restore can rebuild it.

A checkpoint stores method outputs as JSON, which turns a Pydantic model, a
dataclass or an enum into a plain ``dict`` or value. The class is recorded next
to the output under ``output_type`` and used on restore to rebuild the object.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Any

from pydantic import BaseModel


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
    for entry in outputs:
        is_entry = isinstance(entry, dict) and "method" in entry and "output" in entry
        output = entry["output"] if is_entry else entry
        output_type = describe_output_type(output)
        if output_type is None:
            described.append(entry)
        elif is_entry:
            described.append({**entry, OUTPUT_TYPE_KEY: output_type})
        else:
            described.append(
                {"method": "", "output": entry, OUTPUT_TYPE_KEY: output_type}
            )
    return described
