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


OUTPUT_TYPE_KEY = "output_type"

KIND_PYDANTIC = "pydantic"
KIND_DATACLASS = "dataclass"
KIND_ENUM = "enum"


def describe_output_type(value: Any) -> dict[str, str] | None:
    """Describe the class of ``value`` if JSON would lose it.

    Returns ``None`` for values that already round-trip through JSON and for
    classes that cannot be found again by name, such as ones defined inside a
    function.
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

    The live entries are left untouched, so the marker only exists in the
    checkpoint. A bare value, which restore wraps as the output of an unnamed
    method, is wrapped the same way here when its type needs recording.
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
