from __future__ import annotations

import dataclasses
from datetime import date, datetime
import enum
import json
from typing import Any, TypeAlias
import uuid

from pydantic import BaseModel


SerializablePrimitive: TypeAlias = str | int | float | bool | None
Serializable: TypeAlias = (
    SerializablePrimitive | list["Serializable"] | dict[str, "Serializable"]
)


def to_serializable(
    obj: Any,
    exclude: set[str] | None = None,
    max_depth: int = 5,
    _current_depth: int = 0,
    _ancestors: set[int] | None = None,
) -> Serializable:
    """Converts a Python object into a JSON-compatible representation.

    Supports primitives, datetime objects, collections, dictionaries,
    dataclasses, and Pydantic models. Recursion depth is limited to prevent
    infinite nesting.
    Non-convertible objects default to their string representations.

    Args:
        obj: Object to transform.
        exclude: Set of keys to exclude from the result.
        max_depth: Maximum recursion depth. Defaults to 5. Values less than or
            equal to 0 disable the depth limit.
        _current_depth: Current recursion depth (for internal use).
        _ancestors: Set of ancestor object ids for cycle detection (for internal use).

    Returns:
        Serializable: A JSON-compatible structure.
    """
    if isinstance(obj, enum.Enum):
        # Unwrapping is not nesting: the value keeps the current depth so a
        # member at the depth limit still serializes to its native form.
        # Primitives bypass the depth cutoff entirely (they cannot nest).
        value = obj.value
        if isinstance(value, (str, int, float, bool, type(None))):
            return value
        if isinstance(value, uuid.UUID):
            return str(value)
        if isinstance(value, (date, datetime)):
            return value.isoformat()
        if max_depth > 0 and _current_depth >= max_depth:
            return repr(value)
        return to_serializable(
            value,
            exclude=exclude,
            max_depth=max_depth,
            _current_depth=_current_depth,
            _ancestors=_ancestors,
        )

    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()

    # Only containers are cut off: a scalar at the limit is already its value.
    if max_depth > 0 and _current_depth >= max_depth:
        return repr(obj)

    if exclude is None:
        exclude = set()

    if _ancestors is None:
        _ancestors = set()

    object_id = id(obj)
    if object_id in _ancestors:
        return f"<circular_ref:{type(obj).__name__}>"
    new_ancestors = _ancestors | {object_id}

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            field.name: to_serializable(
                obj=getattr(obj, field.name),
                exclude=exclude,
                max_depth=max_depth,
                _current_depth=_current_depth + 1,
                _ancestors=new_ancestors,
            )
            for field in dataclasses.fields(obj)
            if field.name not in exclude
        }
    if isinstance(obj, (list, tuple, set)):
        return [
            to_serializable(
                item,
                exclude=exclude,
                max_depth=max_depth,
                _current_depth=_current_depth + 1,
                _ancestors=new_ancestors,
            )
            for item in obj
        ]
    if isinstance(obj, dict):
        return {
            _to_serializable_key(key): to_serializable(
                obj=value,
                exclude=exclude,
                max_depth=max_depth,
                _current_depth=_current_depth + 1,
                _ancestors=new_ancestors,
            )
            for key, value in obj.items()
            if key not in exclude
        }
    if isinstance(obj, BaseModel):
        try:
            return to_serializable(
                obj=obj.model_dump(mode="json", exclude=exclude, serialize_as_any=True),
                max_depth=max_depth,
                _current_depth=_current_depth + 1,
                _ancestors=new_ancestors,
            )
        except Exception:
            try:
                return {
                    _to_serializable_key(k): to_serializable(
                        v,
                        max_depth=max_depth,
                        _current_depth=_current_depth + 1,
                        _ancestors=new_ancestors,
                    )
                    for k, v in obj.__dict__.items()
                    if k not in (exclude or set())
                    and not getattr(type(obj).model_fields.get(k), "exclude", False)
                }
            except Exception:
                return repr(obj)
    return repr(obj)


def _to_serializable_key(key: Any) -> str:
    if isinstance(key, enum.Enum):
        return _to_serializable_key(key.value)
    if isinstance(key, (str, int)):
        return str(key)
    if isinstance(key, float):
        # repr, not str: keeps the key stable for equal float values instead
        # of falling through to the id-based fallback below.
        return repr(key)
    if isinstance(key, uuid.UUID):
        return str(key)
    if isinstance(key, (date, datetime)):
        return key.isoformat()
    if isinstance(key, (tuple, list)):
        # Deterministic for value tuples: no object id, unlike opaque objects.
        # Elements go through the value serializer first (Enum/UUID/date
        # collapse to their native forms, nested tuples recurse), then render
        # as JSON, so equivalent elements share one key instead of diverging
        # on repr (<Status.OK: 'ok'> vs 'ok', UUID('...') vs the bare string).
        return json.dumps([to_serializable(v) for v in key])
    return f"key_{id(key)}_{key!r}"


def to_string(obj: Any) -> str | None:
    """Serializes an object into a JSON string.

    Args:
        obj: Object to serialize.

    Returns:
        A JSON-formatted string or `None` if empty.
    """
    serializable = to_serializable(obj)
    if serializable is None:
        return None
    return json.dumps(serializable)
