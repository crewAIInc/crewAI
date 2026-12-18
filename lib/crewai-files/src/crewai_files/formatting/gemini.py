"""Gemini content block formatter."""

from __future__ import annotations

import base64
from typing import Any

from crewai_files.core.resolved import (
    FileReference,
    InlineBase64,
    InlineBytes,
    ResolvedFileType,
    UrlReference,
)


class GeminiFormatter:
    """Formats resolved files into Gemini content blocks."""

    @staticmethod
    def supports_content_type(content_type: str) -> bool:
        """Return whether ``format_block`` can build a block for a MIME type.

        Gemini forwards the file's own MIME type in ``inlineData`` or
        ``fileData`` and rejects an unsupported one itself, so the formatter
        has no list of its own.

        Args:
            content_type: MIME type of the file.

        Returns:
            True for any non-empty MIME type.
        """
        return bool(content_type)

    @staticmethod
    def format_block(resolved: ResolvedFileType) -> dict[str, Any]:
        """Format a resolved file into a Gemini content block.

        Args:
            resolved: Resolved file.

        Returns:
            Content block dict.

        Raises:
            TypeError: If resolved type is not supported.
        """
        if isinstance(resolved, FileReference):
            if not resolved.file_uri:
                raise ValueError("Gemini requires file_uri for FileReference")
            return {
                "fileData": {
                    "mimeType": resolved.content_type,
                    "fileUri": resolved.file_uri,
                }
            }

        if isinstance(resolved, UrlReference):
            return {
                "fileData": {
                    "mimeType": resolved.content_type,
                    "fileUri": resolved.url,
                }
            }

        if isinstance(resolved, InlineBase64):
            return {
                "inlineData": {
                    "mimeType": resolved.content_type,
                    "data": resolved.data,
                }
            }

        if isinstance(resolved, InlineBytes):
            return {
                "inlineData": {
                    "mimeType": resolved.content_type,
                    "data": base64.b64encode(resolved.data).decode("ascii"),
                }
            }

        raise TypeError(f"Unexpected resolved type: {type(resolved).__name__}")
