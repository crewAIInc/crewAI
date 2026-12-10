"""Which of a turn's input files a model takes, and which read_file reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from crewai_files import FileInput


def split_files_for_llm(
    llm: Any, files: dict[str, FileInput]
) -> tuple[dict[str, FileInput], dict[str, FileInput]]:
    """Split input files into those sent to the model and those it can't take.

    A file is sent to the model only when its provider accepts that content
    type. The rest are dropped from the request, so an agent reads them with
    the read_file tool instead.

    Args:
        llm: The agent's LLM.
        files: Input files by name.

    Returns:
        (files the model takes natively, files that need read_file). A value
        that isn't a file object is in neither.
    """
    from crewai.llms.base_llm import BaseLLM

    supported_types: list[str] = []
    if isinstance(llm, BaseLLM) and llm.supports_multimodal():
        try:
            from crewai_files import get_supported_content_types
        except ImportError:
            pass
        else:
            provider = (
                getattr(llm, "provider", None)
                or getattr(llm, "model", None)
                or "openai"
            )
            supported_types = get_supported_content_types(
                provider, getattr(llm, "api", None)
            )

    native: dict[str, FileInput] = {}
    needs_tool: dict[str, FileInput] = {}
    for name, file_input in files.items():
        # Only file objects are sorted; a raw value passes through as before.
        if not isinstance(getattr(file_input, "content_type", None), str):
            continue
        if any(file_input.content_type.startswith(t) for t in supported_types):
            native[name] = file_input
        else:
            needs_tool[name] = file_input
    return native, needs_tool


def describe_input_files(
    native: dict[str, FileInput], needs_tool: dict[str, FileInput]
) -> str:
    """List input files for the prompt, saying which ones read_file reads."""
    lines: list[str] = []
    if native:
        lines.append("Input files (content already loaded in conversation):")
        for name, file_input in native.items():
            lines.append(f'  - "{name}" ({file_input.filename or name})')
    if needs_tool:
        lines.append(
            "Available input files (use the name in quotes with read_file tool):"
        )
        for name, file_input in needs_tool.items():
            filename = file_input.filename or name
            lines.append(f'  - "{name}" ({filename}, {file_input.content_type})')
    return "\n".join(lines)
