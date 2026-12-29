"""Which of a turn's input files a model takes, and which read_file reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from crewai_files import FileInput

    from crewai.tools.base_tool import BaseTool

READ_FILE = "read_file"


def split_files_for_llm(
    llm: Any, files: dict[str, FileInput]
) -> tuple[dict[str, FileInput], dict[str, FileInput]]:
    """Split input files into those sent to the model and those it can't take.

    By default a file is sent to the model only when CrewAI's table lists its
    content type for the provider. The rest are dropped from the request, so an
    agent reads them with the read_file tool instead. A file's ``native``
    field overrides that: ``True`` sends it to the model whatever the table
    says (as long as the model takes files at all), and ``False`` always has
    the agent read it with the tool.

    Args:
        llm: The agent's LLM.
        files: Input files by name.

    Returns:
        (files the model takes natively, files that need read_file). A value
        that isn't a file object is in neither.
    """
    from crewai.llms.base_llm import BaseLLM

    takes_files = isinstance(llm, BaseLLM) and llm.supports_multimodal()
    supported_types: list[str] = []
    if takes_files:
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
        choice = getattr(file_input, "native", None)
        if choice is False:
            needs_tool[name] = file_input
        elif (choice is True and takes_files) or (
            choice is None
            and any(file_input.content_type.startswith(t) for t in supported_types)
        ):
            native[name] = file_input
        else:
            needs_tool[name] = file_input
    return native, needs_tool


def with_read_file_tool(
    tools: list[BaseTool], files: dict[str, FileInput]
) -> tuple[list[BaseTool], str]:
    """The tools with one that reads *files*, and that tool's name.

    The caller's own tools are never dropped. A ReadFileTool among them is
    replaced by a copy that also reads *files*. Any other tool already named
    read_file (an MCP filesystem server's, for one) keeps that name, and the
    files get a tool under another name, which the prompt's listing gives.
    """
    from crewai.tools.agent_tools.read_file_tool import ReadFileTool
    from crewai.utilities.string_utils import sanitize_tool_name

    taken = {sanitize_tool_name(tool.name): tool for tool in tools}
    existing = taken.get(READ_FILE)
    if existing is None:
        reader = ReadFileTool()
        reader.set_files(files)
        return [*tools, reader], READ_FILE
    if isinstance(existing, ReadFileTool):
        # A copy keeps the caller's class and settings (keep_across_turns,
        # max_usage_count), and leaves the caller's own instance unchanged.
        reader = existing.model_copy()
        reader.set_files({**(existing._files or {}), **files})
        return [reader if tool is existing else tool for tool in tools], READ_FILE

    name, suffix = "read_input_file", 1
    while name in taken:
        suffix += 1
        name = f"read_input_file_{suffix}"
    reader = ReadFileTool(name=name)
    reader.set_files(files)
    return [*tools, reader], name


def describe_input_files(
    native: dict[str, FileInput],
    needs_tool: dict[str, FileInput],
    tool_name: str = READ_FILE,
) -> str:
    """List input files for the prompt, saying which tool reads the others."""
    lines: list[str] = []
    if native:
        lines.append("Input files (content already loaded in conversation):")
        for name, file_input in native.items():
            lines.append(f'  - "{name}" ({file_input.filename or name})')
    if needs_tool:
        lines.append(
            f"Available input files (use the name in quotes with {tool_name} tool):"
        )
        for name, file_input in needs_tool.items():
            filename = file_input.filename or name
            lines.append(f'  - "{name}" ({filename}, {file_input.content_type})')
    return "\n".join(lines)
