"""The parts of the Model Context Protocol wire format that CrewAI reads.

Attribute names are the protocol's own (``inputSchema``, ``isError``,
``mimeType``), so a value reads the same here as in the specification.
Fields this module does not name are kept, because later protocol revisions
add them.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


LATEST_PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    LATEST_PROTOCOL_VERSION,
)


class JSONRPCError(BaseModel):
    """The ``error`` member of a JSON-RPC response."""

    code: int
    message: str


class JSONRPCMessage(BaseModel):
    """One JSON-RPC 2.0 message: a request, a notification or a response."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    method: str | None = None
    params: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: JSONRPCError | None = None

    def to_wire(self) -> dict[str, Any]:
        """Return the JSON object to send: the members this message uses."""
        return {
            key: value for key, value in self.model_dump().items() if value is not None
        }


class _ProtocolModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class InitializeResult(_ProtocolModel):
    """The server's answer to ``initialize``."""

    protocolVersion: str  # noqa: N815 - protocol field name
    capabilities: dict[str, Any] | None = None


class Tool(_ProtocolModel):
    """A tool a server offers."""

    name: str
    description: str | None = None
    inputSchema: dict[str, Any]  # noqa: N815 - protocol field name


class ListToolsResult(_ProtocolModel):
    """One page of ``tools/list``."""

    tools: list[Tool]
    nextCursor: str | None = None  # noqa: N815 - protocol field name


class TextContent(_ProtocolModel):
    """Text in a tool result or prompt message."""

    type: Literal["text"]
    text: str


class ImageContent(_ProtocolModel):
    """A base64 image in a tool result or prompt message."""

    type: Literal["image"]
    data: str
    mimeType: str  # noqa: N815 - protocol field name


class AudioContent(_ProtocolModel):
    """Base64 audio in a tool result or prompt message."""

    type: Literal["audio"]
    data: str
    mimeType: str  # noqa: N815 - protocol field name


class ResourceLink(_ProtocolModel):
    """A pointer to a resource the server can serve."""

    type: Literal["resource_link"]
    uri: str
    name: str


class TextResourceContents(_ProtocolModel):
    """The text of an embedded resource."""

    uri: str
    text: str
    mimeType: str | None = None  # noqa: N815 - protocol field name


class BlobResourceContents(_ProtocolModel):
    """The base64 bytes of an embedded resource."""

    uri: str
    blob: str
    mimeType: str | None = None  # noqa: N815 - protocol field name


class EmbeddedResource(_ProtocolModel):
    """A resource carried inside a tool result or prompt message."""

    type: Literal["resource"]
    resource: TextResourceContents | BlobResourceContents


ContentBlock = Annotated[
    TextContent | ImageContent | AudioContent | ResourceLink | EmbeddedResource,
    Field(discriminator="type"),
]


class CallToolResult(_ProtocolModel):
    """The server's answer to ``tools/call``."""

    meta: dict[str, Any] | None = Field(default=None, alias="_meta")
    content: list[ContentBlock] = []
    structuredContent: dict[str, Any] | None = None  # noqa: N815 - protocol field name
    isError: bool = False  # noqa: N815 - protocol field name


class PromptArgument(_ProtocolModel):
    """An argument a prompt template accepts."""

    name: str
    description: str | None = None
    required: bool | None = None


class Prompt(_ProtocolModel):
    """A prompt template a server offers."""

    name: str
    description: str | None = None
    arguments: list[PromptArgument] | None = None


class ListPromptsResult(_ProtocolModel):
    """One page of ``prompts/list``."""

    prompts: list[Prompt]
    nextCursor: str | None = None  # noqa: N815 - protocol field name


class PromptMessage(_ProtocolModel):
    """One message of a rendered prompt."""

    role: Literal["user", "assistant"]
    content: ContentBlock


class GetPromptResult(_ProtocolModel):
    """The server's answer to ``prompts/get``."""

    description: str | None = None
    messages: list[PromptMessage]


class Resource(_ProtocolModel):
    """A resource a server offers."""

    name: str
    uri: str
    title: str | None = None
    description: str | None = None
    mimeType: str | None = None  # noqa: N815 - protocol field name
    size: int | None = None


class ResourceTemplate(_ProtocolModel):
    """A parameterized resource template a server offers."""

    name: str
    uriTemplate: str  # noqa: N815 - protocol field name
    title: str | None = None
    description: str | None = None
    mimeType: str | None = None  # noqa: N815 - protocol field name


class ListResourcesResult(_ProtocolModel):
    """One page of ``resources/list``."""

    resources: list[Resource]
    nextCursor: str | None = None  # noqa: N815 - protocol field name


class ListResourceTemplatesResult(_ProtocolModel):
    """One page of ``resources/templates/list``."""

    resourceTemplates: list[ResourceTemplate]  # noqa: N815 - protocol field name
    nextCursor: str | None = None  # noqa: N815 - protocol field name


class ReadResourceResult(_ProtocolModel):
    """The server's answer to ``resources/read``."""

    contents: list[TextResourceContents | BlobResourceContents]
