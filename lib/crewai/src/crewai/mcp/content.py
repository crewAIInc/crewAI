"""Flatten MCP tool result content into the text an agent sees."""

from typing import Any

from pydantic import AnyUrl, ValidationError


def validate_resource_uri(uri: str) -> AnyUrl:
    """Validate and parse an MCP resource URI string into ``AnyUrl``.

    Args:
        uri: Candidate resource URI string.

    Returns:
        Validated ``AnyUrl`` instance.

    Raises:
        ValueError: If ``uri`` is empty, contains whitespace, or lacks a scheme.
    """
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError(f"Invalid MCP resource URI: {uri!r}")
    cleaned = uri.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid MCP resource URI: {uri!r}")
    try:
        return AnyUrl(cleaned)
    except ValidationError as e:
        raise ValueError(f"Invalid MCP resource URI: {uri!r}") from e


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


def resource_contents_to_text(contents: Any) -> str:
    """Flatten ``ReadResourceResult.contents`` items into agent-safe text.

    Text resource entries keep their ``text`` payload joined by newlines.
    Binary blob entries become placeholders such as
    ``[blob: image/png, file:///diagram.png]`` so raw base64 payloads never
    bloat the model context.

    Args:
        contents: The ``contents`` sequence from ``ReadResourceResult``.

    Returns:
        Flattened text representation joined with newlines.
    """
    from mcp.types import BlobResourceContents, TextResourceContents

    if not isinstance(contents, list):
        return str(contents)

    parts: list[str] = []
    for item in contents:
        if isinstance(item, TextResourceContents):
            parts.append(item.text)
        elif isinstance(item, BlobResourceContents):
            mime_type = item.mimeType or "application/octet-stream"
            parts.append(f"[blob: {mime_type}, {item.uri}]")
        elif hasattr(item, "text"):
            parts.append(str(item.text))
        elif hasattr(item, "blob"):
            mime_type = getattr(item, "mimeType", None) or "application/octet-stream"
            parts.append(f"[blob: {mime_type}, {getattr(item, 'uri', '')}]")
        else:
            parts.append(str(item))
    return "\n".join(parts)
