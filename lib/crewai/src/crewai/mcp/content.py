"""Flatten MCP tool result content into the text an agent sees."""

import json
from typing import Any


def content_blocks_to_text(content: Any) -> str:
    """Join every block of an MCP ``CallToolResult.content`` into one string.

    Text blocks and embedded text resources keep their text, one block per
    line. Image, audio, blob and link blocks become short typed placeholders
    such as ``[image: image/png]``; their base64 ``data`` and ``blob`` fields
    are not copied into the result.

    Args:
        content: The ``content`` list of a ``CallToolResult``.

    Returns:
        The text of all blocks joined with newlines.
    """
    from mcp.types import (
        AudioContent,
        EmbeddedResource,
        ImageContent,
        ResourceLink,
        TextContent,
        TextResourceContents,
    )

    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, EmbeddedResource):
            resource = block.resource
            if isinstance(resource, TextResourceContents):
                parts.append(resource.text)
            else:
                parts.append(f"[{block.type}: {resource.uri}]")
        elif isinstance(block, ResourceLink):
            parts.append(f"[{block.type}: {block.uri}]")
        elif isinstance(block, (ImageContent, AudioContent)):
            parts.append(f"[{block.type}: {block.mimeType}]")
        else:
            parts.append(str(block))
    return "\n".join(parts)


def call_tool_result_to_text(result: Any) -> str:
    """Flatten a whole MCP ``CallToolResult`` into agent-facing text.

    Content blocks win when present. Servers may legally return only
    ``structuredContent`` with an empty ``content`` list (the text copy is
    a SHOULD in the MCP spec), so fall back to its JSON form. A result
    with neither yields an empty string; the Python repr of the result
    object must never reach the model.
    """
    content = getattr(result, "content", None)
    if content:
        return content_blocks_to_text(content)
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, default=str)
    return ""
