"""Older tool results of a conversation, sent as outlines, and the tool that rereads them.

Later turns see the tool calls and results that led to each earlier reply. Only
the latest reply that called tools keeps its results whole. An older result that
lists items (emails, events, rows) is sent as an outline with one line per item,
and ``read_saved_result`` returns whole items from it. The conversation already
keeps every result whole, so nothing new is stored.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import re
from typing import Any, cast

from pydantic import BaseModel, Field, field_validator

from crewai.tools.agent_state import _count_tokens
from crewai.tools.base_tool import BaseTool
from crewai.utilities.types import LLMMessage


READ_TOOL = "read_saved_result"
# The most an outline, or what the reader returns, may add to a request.
# Item fields are told apart by their length in characters, which is a shape,
# not a budget.
_MAX_TOKENS = 6_000
_CUT = "\n… outline cut here: later items are not shown, but the saved result has them"
# The columns an outline keeps first when items differ in more than seven fields.
_FIRST = (
    "id sender from to summary subject title name email status timestamp date start end "
    "datetime amount total count labelids labels category location type"
).split()
_ENCODED = re.compile(r"^[A-Za-z0-9_\-+/=]{200,}$")


def _item_lists(
    node: Any, path: str = "", depth: int = 0
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """The lists of objects in a result, without looking inside their items."""
    if isinstance(node, list) and node and all(isinstance(x, dict) for x in node):
        yield path or "items", node
    elif isinstance(node, dict) and depth < 3:
        for key, value in node.items():
            yield from _item_lists(value, f"{path}.{key}" if path else key, depth + 1)


def _outside_lists(node: Any, depth: int = 0) -> Any:
    """What a result holds besides the lists ``_item_lists`` finds, or None."""
    if isinstance(node, list) and node and all(isinstance(x, dict) for x in node):
        return None
    if isinstance(node, dict) and depth < 3:
        kept = {
            key: rest
            for key, value in node.items()
            if (rest := _outside_lists(value, depth + 1)) is not None
        }
        return kept or None
    return node


def _shown_fields(data: Any) -> dict[str, Any]:
    """The top-level values an outline shows in its ``fields:`` line."""
    if not isinstance(data, dict):
        return {}
    short = [
        (k, v)
        for k, v in data.items()
        if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 90
    ]
    return dict(short[:10])


def _hidden_fields(data: Any) -> dict[str, Any]:
    """What a result holds that neither its items nor its ``fields:`` line carry."""
    shown = _shown_fields(data)
    rest = _outside_lists(data) or {}
    return {k: v for k, v in rest.items() if k not in shown}


def _short_fields(
    item: dict[str, Any], prefix: str = "", depth: int = 0
) -> dict[str, str]:
    """An item's short values, nested keys joined with dots."""
    fields: dict[str, str] = {}
    for key, value in item.items():
        if isinstance(value, dict) and depth < 2:
            fields.update(_short_fields(value, f"{prefix}{key}.", depth + 1))
            continue
        if isinstance(value, list) and all(
            isinstance(x, (str, int, float)) for x in value
        ):
            value = ",".join(str(x) for x in value)
        if isinstance(value, (str, int, float, bool)) and 0 < len(str(value)) <= 120:
            fields[f"{prefix}{key}"] = str(value).replace("\n", " ")
    return fields


def _rank(column: str) -> int:
    last = column.lower().split(".")[-1]
    return next(
        (i for i, first in enumerate(_FIRST) if last.endswith(first)), len(_FIRST)
    )


def _outline(text: str, llm: Any) -> str | None:
    """Every item of a result, one line each, with only the fields that tell items apart.

    None for a result that does not list objects.
    """
    try:
        lists = list(_item_lists(data := json.loads(text)))
    except (ValueError, RecursionError):
        # Malformed or too deeply nested to parse: the result is sent whole.
        return None
    if not lists:
        return None
    lines: list[str] = []
    if top := [f"{k}={v}" for k, v in _shown_fields(data).items()]:
        lines.append(f"fields: {', '.join(top)}")
    if hidden := list(_hidden_fields(data)):
        lines.append(
            f"other fields, returned by every reread: {', '.join(hidden[:20])}"
        )
    for path, items in lists:
        rows = [_short_fields(item) for item in items]
        keys = list(dict.fromkeys(key for row in rows for key in row))
        same = [
            k
            for k in keys
            if len(rows) > 1 and all(row.get(k) == rows[0].get(k) for row in rows)
        ]
        # A column equal to an earlier one, or holding only links, tells no item apart.
        repeats = [
            k
            for i, k in enumerate(keys)
            if any(all(r.get(k) == r.get(e) for r in rows) for e in keys[:i])
        ]
        columns = [k for k in keys if k not in same and k not in repeats]
        links = [
            k
            for k in columns
            if all(str(r[k]).startswith("http") for r in rows if k in r)
        ]
        if len(columns) - len(links) >= 2:
            columns = [k for k in columns if k not in links]
        first = sorted(columns, key=lambda k: (_rank(k), keys.index(k)))[:7]
        columns = [k for k in columns if k in first]
        fixed = ", ".join(f"{k}={rows[0][k][:60]}" for k in same[:6])
        lines.append(
            f"{path}: {len(rows)} item(s)" + (f"; same in all: {fixed}" if same else "")
        )
        lines.append("columns: " + " | ".join(columns))
        lines += [" | ".join(row.get(k, "") for k in columns) for row in rows]
    outline = "\n".join(lines)
    size = _count_tokens(outline, llm, _MAX_TOKENS)
    if size <= _MAX_TOKENS:
        return outline
    return outline[: len(outline) * _MAX_TOKENS // size].rsplit("\n", 1)[0] + _CUT


def outline_older_results(
    tool_messages: list[LLMMessage], saved: dict[str, str], llm: Any = None
) -> list[LLMMessage]:
    """An earlier reply's tool calls and results, each result that lists items as an outline.

    Each outlined result goes into ``saved`` whole, by its tool call id. ``llm``
    counts an outline's tokens near its budget.
    """
    calls: dict[str, tuple[str, str]] = {}
    for message in tool_messages:
        for call in message.get("tool_calls") or []:
            # A result whose call lacks its id or name is sent whole.
            function = call.get("function") or {}
            if call.get("id") and function.get("name"):
                arguments = str(function.get("arguments", ""))[:300]
                calls[call["id"]] = (function["name"], arguments)
    sent: list[LLMMessage] = []
    for message in tool_messages:
        content, ref = message.get("content"), str(message.get("tool_call_id"))
        if (
            not isinstance(content, str)
            or ref not in calls
            or (outline := _outline(content, llm)) is None
        ):
            sent.append(message)
            continue
        saved[ref] = content
        tool, arguments = calls[ref]
        listed = "the first items" if outline.endswith(_CUT) else "every item"
        text = (
            f"[Earlier tool result saved as ref {ref}: {tool}({arguments}) returned "
            f"{len(content):,} characters. The whole result is saved; this outline "
            f"lists {listed} in it:\n{outline}\nTo use any of these items, get them "
            f'whole with {READ_TOOL} (ref "{ref}", matching their ids or words) '
            f"instead of calling {tool} again. Call {tool} again only for something "
            "newer than this result or something it does not contain.]"
        )
        sent.append(cast(LLMMessage, {**message, "content": text}))
    return sent


def _readable(node: Any) -> Any:
    """An item as the read tool returns it: encoded data left out, very long text cut."""
    if isinstance(node, dict):
        return {key: _readable(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_readable(value) for value in node]
    if isinstance(node, str) and _ENCODED.match(node):
        return f"[encoded data, {len(node):,} characters, left out]"
    if isinstance(node, str) and len(node) > 8_000:
        return f"{node[:8_000]}… [{len(node) - 8_000:,} more characters]"
    return node


class _ReadSavedResultArgs(BaseModel):
    ref: str = Field(
        description="The ref of an earlier tool result, as its outline gives it."
    )
    matching: list[str] | None = Field(
        default=None,
        description="Ids from the outline, or words, names or numbers: returns the whole items that "
        'contain any of them, e.g. ["LeadRocket", "CoinVault"]. Leave out to get every item.',
    )

    @field_validator("matching", mode="before")
    @classmethod
    def _one_is_fine(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value


class ReadSavedResult(BaseTool):
    """Returns whole items of the older tool results that a conversation sends as outlines."""

    name: str = READ_TOOL
    description: str = (
        "Reread a tool result from an earlier turn of this conversation. Earlier results are saved whole, "
        "so read what you need here instead of calling the tool that produced them again. Each appears as "
        "'[Earlier tool result saved as ref ...]' with an outline of its items, one per line. Pass the ids of the "
        "items you need, as the outline shows them, to get them in full, or several words at once to get "
        "every item that contains any of them. Call the original tool again only when you need something "
        "newer than the saved result, or something it never contained."
    )
    args_schema: type[BaseModel] = _ReadSavedResultArgs
    saved: dict[str, str] = Field(default_factory=dict, exclude=True)
    llm: Any = Field(default=None, exclude=True)

    def _run(self, ref: str, matching: list[str] | None = None) -> str:
        text = self.saved.get(ref.strip())
        if text is None:
            return (
                f"No saved result has ref {ref!r}. Saved refs: {', '.join(self.saved)}."
            )
        try:
            return self._read(ref, text, matching)
        except RecursionError:
            return (
                f"The items in ref {ref} are nested too deeply to show here. Call the "
                "tool that produced the result again for what you need."
            )

    def _read(self, ref: str, text: str, matching: list[str] | None) -> str:
        data = json.loads(text)
        items = [item for _, found in _item_lists(data) for item in found]
        words = [word.strip().lower() for word in matching or [] if word.strip()]
        if matching and not words:
            return (
                "Give ids or words to match, or leave matching out to get every item."
            )
        lines = [json.dumps(_readable(item), ensure_ascii=False) for item in items]
        picked = [
            i
            for i, line in enumerate(lines)
            if not words or any(w in line.lower() for w in words)
        ]
        head = f"ref {ref}: {len(picked)} of {len(items)} item(s)" + (
            f" contain any of {matching}" if words else ""
        )
        # A single record with a list in it keeps most of itself outside the items.
        if rest := _hidden_fields(data):
            head += f"\nother fields: {json.dumps(_readable(rest), ensure_ascii=False)}"
        body = "\n".join(lines[i] for i in picked)
        reply = f"{head}\n{body}"
        if _count_tokens(reply, self.llm, _MAX_TOKENS) <= _MAX_TOKENS:
            return reply
        return (
            f"{head}; too many to show whole, so one line each. Ask for a few of them by id to see them in full.\n"
            f"{_outline(json.dumps({'items': [items[i] for i in picked]}), self.llm)}"
        )
