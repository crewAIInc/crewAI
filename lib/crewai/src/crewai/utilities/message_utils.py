"""Shared helpers for creating and rendering LLM messages."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
import re
from typing import Any, Final, Literal

from crewai.utilities.i18n import I18N_DEFAULT
from crewai.utilities.types import LLMMessage


# The tags that delimit the conversation and the summary in a summary request.
_SUMMARY_PROMPT_TAG: Final[re.Pattern[str]] = re.compile(
    r"<(?=\s*/?\s*(?:conversation|summary)\b)", re.IGNORECASE
)


_run_messages: ContextVar[tuple[object, list[list[LLMMessage]]] | None] = ContextVar(
    "crewai_run_messages", default=None
)


@contextmanager
def run_messages(task: object) -> Generator[list[list[LLMMessage]], None, None]:
    """Collect the messages of one run of ``task``, isolated from concurrent ones.

    Works like ``tool_failure_collector``: the agent, and the task itself, may be
    running elsewhere at the same time. Holds one conversation per recording, the last
    being the run's. None at all means the agent doesn't record, which is not the same
    as an empty conversation.
    """
    conversations: list[list[LLMMessage]] = []
    token = _run_messages.set((task, conversations))
    try:
        yield conversations
    finally:
        _run_messages.reset(token)


def record_run_messages(task: object, messages: list[LLMMessage]) -> None:
    """Give the current run of ``task`` its messages."""
    active = _run_messages.get()
    # A coworker asked for help during the run has a task of its own.
    if active is not None and active[0] is task:
        active[1].append(messages)


def message_content_text(msg: LLMMessage) -> str:
    """Return text content without rendering multimodal parts as Python reprs."""
    content = msg.get("content")
    if content is None:
        return ""
    if not isinstance(content, list):
        return str(content)

    text_parts = [
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]
    return " ".join(text_parts) if text_parts else "[multimodal content]"


def format_message_for_llm(
    prompt: str, role: Literal["user", "assistant", "system"] = "user"
) -> LLMMessage:
    """Create an LLM message with trailing whitespace removed."""
    return {"role": role, "content": prompt.rstrip()}


def _message_label(name: object) -> str:
    """One-line label for a tool name, which a model or MCP server chose.

    Whitespace is collapsed and brackets are replaced, so a name cannot start
    a line of its own or close the label early and pass the rest off as a
    message from someone else.
    """
    if name is None:
        return "unknown"
    label = re.sub(r"[\[\]()]", "_", " ".join(str(name).split()))
    return label or "unknown"


def messages_content_text(messages: list[LLMMessage]) -> str:
    """Render conversation messages with role labels for a text prompt.

    Lines after a message's first are indented, so a tool result can't pass a
    line of its own off as a message from the user.
    """
    lines: list[str] = []
    for message in messages:
        role = message.get("role", "user")
        if role == "system":
            continue
        if role == "assistant":
            prefix = "[ASSISTANT]:"
        elif role == "tool":
            prefix = f"[TOOL_RESULT ({_message_label(message.get('name'))})]:"
        else:
            prefix = "[USER]:"
        body = message_content_text(message)
        if message.get("content") is None:
            names = [
                _message_label(call.get("function", {}).get("name"))
                for call in message.get("tool_calls") or []
                if isinstance(call, dict) and isinstance(call.get("function"), dict)
            ]
            body = f"[Called tools: {', '.join(names)}]" if names else ""
        body = "\n    ".join(body.splitlines())
        lines.append(f"{prefix} {body}")
    return "\n\n".join(lines)


def build_summary_prompt(chunk: list[LLMMessage]) -> list[LLMMessage]:
    """Build the LLM request used to summarize a conversation chunk.

    Messages can't close the conversation block or open a summary of their own.
    """
    conversation = _SUMMARY_PROMPT_TAG.sub("&lt;", messages_content_text(chunk))
    return [
        format_message_for_llm(
            I18N_DEFAULT.slice("summarizer_system_message"), "system"
        ),
        format_message_for_llm(
            I18N_DEFAULT.slice("summarize_instruction").format(
                conversation=conversation
            )
        ),
    ]


def collect_user_message_files(messages: list[LLMMessage]) -> dict[str, Any]:
    """Merge files attached to user messages."""
    files: dict[str, Any] = {}
    for message in messages:
        if message.get("role") == "user" and message.get("files"):
            files.update(message["files"])
    return files
